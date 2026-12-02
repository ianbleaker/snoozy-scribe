#!/usr/bin/env python3
"""snoozy-scribe menu-bar dictation app.

Hold the hotkey, speak, release: the clip is transcribed with mlx-whisper,
cleaned up by a small mlx-lm model, and pasted into the frontmost app. See
README.md ("Using it").

Threads: rumps owns the main thread. The hotkey tap runs on its own thread
and only enqueues events. A control thread opens and closes the mic. One
worker thread runs all MLX work (warm-up, Whisper, cleanup) so it's
serialized. UI changes from other threads go through `callAfter`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import logging
import queue
import shutil
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path

import rumps
from PyObjCTools.AppHelper import callAfter

from snoozy_scribe import identity, paths, settings_store
from snoozy_scribe.dictation import updater
from snoozy_scribe.dictation.appearance import AppearanceSettings
from snoozy_scribe.dictation.context import context_line, frontmost_context
from snoozy_scribe.dictation.clipboard import copy_selection, paste_text, secure_input_active, set_clipboard_text
from snoozy_scribe.dictation.hotkey_bindings import HotkeyBindings, config_hotkeys, hotkey_dictation_enabled
from snoozy_scribe.dictation.hotkeys import HotkeyTap
from snoozy_scribe.dictation.permissions import all_granted, running_as_bundle
from snoozy_scribe.dictation.recorder import SAMPLE_RATE, Recorder
from snoozy_scribe.dictation.vocab_state import VocabState, get_selected_vocabularies, set_vocabulary_selected
from snoozy_scribe.login_item import login_item_enabled, set_login_item
from snoozy_scribe.server.controller import ServerController
from snoozy_scribe.server.errors import AudioTooLong, BadAudio, DictationUnavailable
from snoozy_scribe.server.download import Downloader
from snoozy_scribe.settings_store import effective_config
from snoozy_scribe.transcribe_window import TranscribeWindow
from snoozy_scribe.vocabulary import (
    VocabularyParseError,
    add_term,
    apply_vocabulary,
    list_vocabularies,
    merge_vocabularies,
    vocabulary_path,
)

log = logging.getLogger("dictate")

# Worker queue item kinds that need the models loaded first. "load" only
# loads them (a hotkey press, wake or unlock). "api" items (dictations from
# other apps through the model server) load them too, but report a failure
# to their caller.
MODEL_ITEM_KINDS = {"clip", "fix", "load"}
# Settings changed a model: drop the loaded ones so the next item loads the new ones.
UNLOAD_ITEM = "unload"
# Longest dictation the model server accepts: a long clip would hold up
# hotkey dictation queued behind it.
API_MAX_SECONDS = 300

APP_BUNDLE_ID = identity.BUNDLE_ID
# Shown in messages, with ~ for the home folder.
LOG_PATH_DISPLAY = f"~/{identity.LOG_PATH.relative_to(Path.home())}"

TITLES = {"idle": "✎", "loading": "✎…", "ready": "✎", "recording": "●", "transcribing": "✎⋯"}
STATUS_LABELS = {
    "idle": "Ready (models load on use)",
    "loading": "Loading models…",
    "ready": "Ready",
    "recording": "Recording…",
    "transcribing": "Transcribing…",
}


# Set by the app when the overlay is on: messages go to the overlay as a toast.
_toast = None
# Set by init_notifications() when the overlay is off and this is the .app.
_center = None
# Held strongly here: the notification center only keeps a weak reference.
_center_delegate = None


def init_notifications() -> None:
    """Send messages to Notification Center, asking permission on first run.

    rumps.notification (the deprecated NSUserNotificationCenter) is never shown
    for this app. Only snoozy-scribe.app uses UNUserNotificationCenter: a terminal
    run is Homebrew's Python.app, which would ask permission as "Python", so it
    keeps the rumps fallback.
    """
    global _center, _center_delegate
    import AppKit

    if AppKit.NSBundle.mainBundle().bundleIdentifier() != APP_BUNDLE_ID:
        log.info("not running as %s.app; Notification Center messages are off", identity.APP_NAME)
        return
    import UserNotifications as UN

    class _Delegate(AppKit.NSObject):
        # Without this, banners are dropped while the app is frontmost, which
        # it is right after an "Add term…" or "Fix last dictation…" dialog.
        def userNotificationCenter_willPresentNotification_withCompletionHandler_(self, _c, _n, handler):
            handler(UN.UNNotificationPresentationOptionBanner | UN.UNNotificationPresentationOptionList)

    def authorized(granted, error):
        # Called off the main thread; logging only.
        log.info("notification authorization: granted=%s error=%s", bool(granted), error)

    center = UN.UNUserNotificationCenter.currentNotificationCenter()
    _center_delegate = _Delegate.alloc().init()
    center.setDelegate_(_center_delegate)
    center.requestAuthorizationWithOptions_completionHandler_(
        UN.UNAuthorizationOptionAlert | UN.UNAuthorizationOptionSound, authorized
    )
    _center = center


def _post_notification(title: str, message: str) -> None:
    import uuid

    import UserNotifications as UN

    content = UN.UNMutableNotificationContent.alloc().init()
    content.setTitle_(title)
    content.setBody_(message)
    request = UN.UNNotificationRequest.requestWithIdentifier_content_trigger_(str(uuid.uuid4()), content, None)

    def done(error):
        if error is not None:
            log.warning("notification not shown: %s", error)

    _center.addNotificationRequest_withCompletionHandler_(request, done)


def notify(message: str, title: str = identity.APP_NAME) -> None:
    """Show a short message. Main thread only."""
    log.info("notify: %s", message)
    if _toast is not None:
        _toast(message)
        return
    try:
        if _center is not None:
            _post_notification(title, message)
        else:
            rumps.notification(title, "", message)
    except Exception:
        log.exception("notification failed")




class DictateApp(rumps.App):
    def __init__(self, config: dict) -> None:
        super().__init__(identity.APP_NAME, title=TITLES["idle"], quit_button="Quit")
        self._config = config
        dictation = config.get("dictation") or {}
        # Theme and glass apply before any window or the pill exists.
        self._appearance = AppearanceSettings()
        self._recorder = Recorder()
        self._vocab = VocabState(notify=lambda m: callAfter(notify, m))
        # Worker thread writes; others only read. "unloaded", "loading" or "ready".
        self._models = "unloaded"
        self._settings = None
        self._cleaner = None
        self._idle_seconds = 60 * float(dictation.get("idle_minutes", 15))
        self._app_context = bool(dictation.get("app_context", True))
        self._context: dict | None = None
        # Newest first: dicts with raw, clean, used_fallback. Memory only.
        self._history: deque[dict] = deque(maxlen=int(dictation.get("history_size", 20)))
        self._history_serial = 0
        # Control thread only: None, "hold" or "toggle".
        self._mode: str | None = None
        self._vocab_names: list[str] | None = None
        settings_store.add_listener(self._settings_changed)

        self._status_item = rumps.MenuItem(STATUS_LABELS["idle"])
        self._vocab_menu = rumps.MenuItem("Vocabulary")
        self._history_menu = rumps.MenuItem("History")
        self._login_item = rumps.MenuItem("Launch at login", callback=self._toggle_login)
        self._login_item.state = login_item_enabled()
        # Model server for other apps (snoozy_scribe/server/).
        self._server = ServerController(notify=notify, dictate=self.dictate_api)
        # Settings › Models downloads; one child process at a time.
        self._downloader = Downloader()
        self._server_item = rumps.MenuItem("Model server", callback=self._toggle_server)
        self._server_status_item = rumps.MenuItem("Model server: off")
        self._unload_item = rumps.MenuItem("Unload models", callback=lambda _s: self._server.unload())
        self._unload_item.hidden = True
        self.menu = [
            self._status_item,
            None,
            self._vocab_menu,
            self._history_menu,
            None,
            rumps.MenuItem("Fix last dictation…", callback=self._fix_last),
            rumps.MenuItem("Add term…", callback=lambda _s: self._add_term_dialog("")),
            # After the menu closes, so ⌘C reaches the app with the selection.
            rumps.MenuItem("Add selected text", callback=lambda _s: self._after_menu(self._add_selection)),
            None,
            self._server_item,
            self._server_status_item,
            self._unload_item,
            None,
            # After the menu closes: showing it switches the activation policy.
            rumps.MenuItem("Transcribe audio…", callback=lambda _s: self._after_menu(self._open_transcribe_window)),
            rumps.MenuItem("Settings…", callback=lambda _s: self._after_menu(self._open_settings_window), key=","),
            rumps.MenuItem("Open settings folder", callback=self._open_settings),
            rumps.MenuItem("Edit cleanup prompt…", callback=self._open_cleanup_prompt),
            self._login_item,
            None,
            *self._release_items(),
        ]
        self._refresh_vocab_menu()
        self._rebuild_history()
        self._overlay = None
        if dictation.get("overlay", True):
            from snoozy_scribe.dictation.overlay import Overlay

            self._overlay = Overlay(level=lambda: self._recorder.level, settings=self._appearance)
            global _toast
            _toast = self._overlay.show_message
        else:
            init_notifications()
        # Picks up vocabulary files added or removed while running.
        self._vocab_timer = rumps.Timer(lambda _t: self._refresh_vocab_menu(), 5)
        self._vocab_timer.start()

        # Hotkey events -> control thread (mic); clips -> worker thread (MLX).
        self._control: queue.Queue = queue.Queue()
        self._clips: queue.Queue = queue.Queue()
        threading.Thread(target=self._control_loop, name="dictate-control", daemon=True).start()
        threading.Thread(target=self._worker_loop, name="dictate-worker", daemon=True).start()
        self._tap = HotkeyTap(
            config_hotkeys(config)["hotkey"],
            on_hold_start=lambda: self._hotkey_event("start", None),
            on_hold_end=lambda valid: self._hotkey_event("stop", valid),
        )
        # Applies config.yaml's bindings plus saved overrides to the tap.
        self._bindings = HotkeyBindings(
            config,
            self._tap,
            handlers={
                "toggle_hotkey": lambda: self._hotkey_event("toggle", None),
                "add_selection_hotkey": lambda: callAfter(self._add_selection),
            },
            can_capture=self._hotkey_refusal,
            prompt=self._show_prompt,
            notify=notify,
        )
        self._tap.start()
        self._transcribe_window: TranscribeWindow | None = None
        self._settings_window = None
        # Terminal runs skip this: their grants belong to Python, not the app.
        if running_as_bundle() and not all_granted():
            # NSApp isn't running until app.run(), so show on the first tick.
            self._after_menu(lambda: self._open_settings_window("Permissions"))

        # Quitting must stop the engine child, remove server.json and stop a
        # model download. The notification center holds its observer weakly,
        # so keep a reference.
        import AppKit
        import Foundation

        from snoozy_scribe import cocoa_ui

        self._server_terminate_observer = cocoa_ui.ActionTarget(lambda _n: self._will_terminate())
        AppKit.NSNotificationCenter.defaultCenter().addObserver_selector_name_object_(
            self._server_terminate_observer, "perform:", AppKit.NSApplicationWillTerminateNotification, None
        )
        self._server.add_listener(self._refresh_server_menu)
        self._server.launch()

        # Preload the models on wake and screen unlock, when the user is about
        # to need them. Both centers hold observers weakly.
        self._preload_observer = cocoa_ui.ActionTarget(lambda _n: self._preload())
        AppKit.NSWorkspace.sharedWorkspace().notificationCenter().addObserver_selector_name_object_(
            self._preload_observer, "perform:", AppKit.NSWorkspaceDidWakeNotification, None
        )
        Foundation.NSDistributedNotificationCenter.defaultCenter().addObserver_selector_name_object_(
            self._preload_observer, "perform:", "com.apple.screenIsUnlocked", None
        )

    # --- UI (main thread) --------------------------------------------------

    def _set_status(self, status: str) -> None:
        self.title = TITLES[status]
        self._status_item.title = STATUS_LABELS[status]
        if self._overlay is not None:
            if status == "recording":
                self._overlay.show_recording()
            elif status == "transcribing":
                self._overlay.show_transcribing()
            else:
                self._overlay.hide_status()

    def _refresh_vocab_menu(self) -> None:
        names = list_vocabularies()
        if names != self._vocab_names:
            if self._vocab_names is not None:
                self._vocab_menu.clear()
            self._vocab_names = names
            for name in names:
                self._vocab_menu.add(rumps.MenuItem(name, callback=self._toggle_vocabulary))
            if not names:
                # No callback, so it shows disabled.
                self._vocab_menu.add(rumps.MenuItem("(none)"))
        if not names:
            return
        selected = get_selected_vocabularies()
        for item in self._vocab_menu.values():
            item.state = item.title in selected

    def _toggle_vocabulary(self, sender) -> None:
        set_vocabulary_selected(sender.title, not sender.state)
        self._refresh_vocab_menu()

    def _add_history(self, raw: str, clean: str, used_fallback: bool) -> None:
        self._history.appendleft({"raw": raw, "clean": clean, "used_fallback": used_fallback})
        self._rebuild_history()

    def _rebuild_history(self) -> None:
        # Before the first add the item has no submenu to clear.
        if self._history_serial or self._history_menu.get("(empty)") is not None:
            self._history_menu.clear()
        if not self._history:
            self._history_menu.add(rumps.MenuItem("(empty)"))
            return
        for entry in self._history:
            label = entry["clean"] if len(entry["clean"]) <= 40 else entry["clean"][:40] + "…"
            item = rumps.MenuItem(label)
            item.add(rumps.MenuItem("Copy cleaned", callback=lambda _s, t=entry["clean"]: set_clipboard_text(t)))
            item.add(rumps.MenuItem("Copy raw", callback=lambda _s, t=entry["raw"]: set_clipboard_text(t)))
            if entry["used_fallback"]:
                item.add(rumps.MenuItem("(fallback used)"))
            # Keys must be unique; identical labels would otherwise collide.
            self._history_serial += 1
            self._history_menu[f"history-{self._history_serial}"] = item

    # --- hotkey binding (main thread) -----------------------------------------

    def _hotkey_refusal(self) -> str | None:
        if not self._tap.active:
            return "Hotkeys need Accessibility first; see Settings… › Permissions."
        if self._mode is not None or self.title not in (TITLES["ready"], TITLES["loading"]):
            return "Wait until dictation is idle before changing a hotkey."
        return None

    def _show_prompt(self, text: str) -> None:
        if self._overlay is not None:
            self._overlay.show_prompt(text)
        else:
            notify(text)

    # --- vocabulary capture (main thread) -------------------------------------

    def _release_items(self) -> list:
        """"Check for Updates…" and "Repair Installation…", then a separator;
        release build only, since Sparkle and the installed libraries belong
        to the release bundle, not the dev app."""
        self._updater = None
        if not identity.IS_RELEASE:
            return []
        items = []
        self._updater = updater.start()
        if self._updater is not None:
            # After the menu closes, so Sparkle's window comes to the front.
            items.append(rumps.MenuItem("Check for Updates…", callback=lambda _s: self._check_for_updates()))
        items.append(rumps.MenuItem("Repair Installation…", callback=lambda _s: self._after_menu(self._repair)))
        return [*items, None]

    def _check_for_updates(self) -> None:
        # After the menu closes, so Sparkle's window comes to the front.
        self._after_menu(lambda: updater.check_for_updates(self._updater))

    def _repair(self) -> None:
        """Delete the installed libraries and relaunch, so the setup window
        reinstalls them. Settings, vocabularies and models are kept."""
        import AppKit

        from snoozy_scribe import cocoa_ui

        AppKit.NSApp.activateIgnoringOtherApps_(True)
        alert = AppKit.NSAlert.alloc().init()
        alert.setMessageText_(f"Repair {identity.APP_NAME}?")
        alert.setInformativeText_(
            "This reinstalls the app's components, then restarts it. "
            "Your settings, vocabularies and downloaded models are kept."
        )
        alert.addButtonWithTitle_("Repair")
        alert.addButtonWithTitle_("Cancel")
        if alert.runModal() != AppKit.NSAlertFirstButtonReturn:
            return
        runtime = paths.DATA_DIR / "runtime"
        log.info("repair: removing %s and relaunching", runtime)
        # Renamed first, so a delete that stops partway can't leave a broken
        # runtime folder that the next launch takes as installed.
        doomed = paths.DATA_DIR / "runtime.removing"
        shutil.rmtree(doomed, ignore_errors=True)
        try:
            runtime.rename(doomed)
        except FileNotFoundError:
            pass
        shutil.rmtree(doomed, ignore_errors=True)
        cocoa_ui.relaunch()

    def _after_menu(self, action) -> None:
        def fire(timer) -> None:
            timer.stop()
            action()

        self._one_shot = rumps.Timer(fire, 0.2)
        self._one_shot.start()

    def _ask(self, title: str, message: str, default: str = "") -> tuple[str, Path] | None:
        """Ask for text and a target file: one button per vocabulary file,
        selected or not, alphabetically."""
        import AppKit

        names = list_vocabularies()
        if not names:
            notify("No vocabulary files. Add one in settings/vocabulary/ first.")
            return None
        window = rumps.Window(
            message=message, title=title, default_text=default, ok=names[0], cancel="Cancel", dimensions=(320, 24)
        )
        for name in names[1:]:
            window.add_button(name)
        AppKit.NSApp.activateIgnoringOtherApps_(True)
        response = window.run()
        # rumps: 0 is cancel, 1 is ok, 2.. are the added buttons in order.
        if response.clicked == 0:
            return None
        if not response.text.strip():
            notify("Nothing entered, so no changes were made.")
            return None
        name = names[0] if response.clicked == 1 else names[response.clicked - 1]
        return response.text.strip(), vocabulary_path(name)

    def _write_term(self, target: Path, term: str, variants: list[str]) -> bool:
        try:
            add_term(target, term, variants)
        except (ValueError, VocabularyParseError) as e:
            rumps.alert(title="Couldn't add term", message=str(e))
            return False
        notify(f"Added {term} to {target.name}")
        return True

    def _fix_last(self, _sender) -> None:
        if not self._history:
            notify("Nothing dictated yet.")
            return
        last = self._history[0]
        answer = self._ask(
            "Fix last dictation",
            f"Last dictation:\n{last['clean']}\n\nType the correction as  wrong -> right",
        )
        if answer is None:
            return
        text, target = answer
        if "->" not in text:
            rumps.alert(title="Couldn't add term", message="Expected  wrong -> right")
            return
        wrong, right = (part.strip() for part in text.split("->", 1))
        if self._write_term(target, right, [wrong]):
            self._clips.put(("fix", last["raw"], None))

    def _add_term_dialog(self, default: str) -> None:
        answer = self._ask("Add term", "Term, or  Term | misheard1, misheard2", default)
        if answer is None:
            return
        text, target = answer
        term, _, variants = text.partition("|")
        self._write_term(target, term.strip(), [v.strip() for v in variants.split(",") if v.strip()])

    def _add_selection(self) -> None:
        selection = copy_selection()
        if not selection or not selection.strip():
            notify("No text selected.")
            return
        self._add_term_dialog(" ".join(selection.split()))

    def _open_transcribe_window(self) -> None:
        # Created once and kept: closing it mid-run only hides it.
        if self._transcribe_window is None:
            self._transcribe_window = TranscribeWindow(standalone=False)
        self._transcribe_window.show()

    def _open_settings_window(self, section: str | None = None) -> None:
        # Built on first open; kept, so sections keep their state.
        if self._settings_window is None:
            from snoozy_scribe.settings_sections.dictation import DictationSection
            from snoozy_scribe.settings_sections.general import GeneralSection
            from snoozy_scribe.settings_sections.model_picker import ModelStatus
            from snoozy_scribe.settings_sections.model_server import ModelServerSection
            from snoozy_scribe.settings_sections.permissions import PermissionsSection
            from snoozy_scribe.settings_sections.transcription import TranscriptionSection
            from snoozy_scribe.settings_window import SettingsWindow

            status = ModelStatus(self._downloader)
            self._settings_window = SettingsWindow(
                [
                    GeneralSection(
                        self._appearance,
                        self._server,
                        status,
                        on_check_updates=self._check_for_updates if self._updater is not None else None,
                        on_repair=(lambda: self._after_menu(self._repair)) if identity.IS_RELEASE else None,
                    ),
                    DictationSection(
                        self._bindings, self._appearance, status, show_section=lambda name: self._settings_window.show(name)
                    ),
                    TranscriptionSection(status),
                    ModelServerSection(self._server, status),
                    PermissionsSection(tap_active=lambda: self._tap.active, can_relaunch=running_as_bundle()),
                ]
            )
        self._settings_window.show(section)

    def _open_settings(self, _sender) -> None:
        subprocess.run(["open", str(paths.SETTINGS_DIR)], check=False)

    def _open_cleanup_prompt(self, _sender) -> None:
        from snoozy_scribe.dictation.cleanup import open_prompt_override

        open_prompt_override("dictation-cleanup.md")

    def _toggle_login(self, sender) -> None:
        # Read the status fresh: the user may have changed it in System Settings.
        error = set_login_item(not login_item_enabled())
        sender.state = login_item_enabled()
        if error:
            rumps.alert(title="Launch at login", message=error)

    def _hotkey_dictation_on(self) -> bool:
        return hotkey_dictation_enabled(self._config)

    def _hotkey_event(self, kind: str, valid) -> None:
        """Hold and toggle hotkeys -> control thread, unless hotkey dictation
        is off. A recording already running can still be stopped, so turning
        the switch off mid-recording never leaves the mic on. Tap thread."""
        if self._hotkey_dictation_on() or self._mode is not None:
            self._control.put((kind, valid))

    def _preload(self) -> None:
        if self._hotkey_dictation_on() and self._models == "unloaded":
            log.info("preloading models (wake or unlock)")
            self._clips.put(("load", None, None))

    # --- model server (main thread) ---------------------------------------

    def _will_terminate(self) -> None:
        self._downloader.shutdown()
        self._server.stop()

    def _toggle_server(self, sender) -> None:
        enabled = not sender.state
        self._server.set_enabled(enabled)
        # Stopping finishes on a thread; show it off right away.
        sender.state = enabled and self._server.running

    def _refresh_server_menu(self) -> None:
        self._server_item.state = self._server.running
        self._server_status_item.title = f"Model server: {self._server.status_label()}"
        self._unload_item.hidden = self._server.engine_state != "running"

    # --- control thread: mic on/off ----------------------------------------

    def _control_loop(self) -> None:
        while True:
            kind, valid = self._control.get()
            try:
                if kind == "start":
                    # Pressing the hold key during a toggle recording does nothing.
                    if self._mode is None:
                        self._start_recording()
                        self._mode = "hold"
                        callAfter(self._set_status, "recording")
                elif kind == "stop":
                    if self._mode == "hold":
                        self._mode = None
                        self._finish_recording(valid)
                elif kind == "toggle":
                    if self._mode == "toggle":
                        self._mode = None
                        self._finish_recording(True)
                    else:
                        # The chord can arrive mid-hold when it uses the hold key
                        # (ctrl + right Option + d). Restart as a toggle recording.
                        if self._mode == "hold":
                            self._recorder.stop()
                        self._start_recording()
                        self._mode = "toggle"
                        callAfter(self._set_status, "recording")
            except Exception:
                log.exception("recording %s failed", kind)
                self._mode = None
                callAfter(notify, f"Recording failed; see {LOG_PATH_DISPLAY}.")
                callAfter(self._set_status, self._resting_status())

    def _start_recording(self) -> None:
        self._recorder.start()
        # Recording doesn't need the models, so they load while the user speaks.
        if self._models == "unloaded":
            self._clips.put(("load", None, None))
        self._context = frontmost_context() if self._app_context else None

    def _finish_recording(self, valid: bool) -> None:
        audio = self._recorder.stop()
        if not valid:
            log.info("hold cancelled; discarded %.1fs", len(audio) / SAMPLE_RATE)
            callAfter(self._set_status, self._resting_status())
            return
        callAfter(self._set_status, "transcribing")
        self._clips.put(("clip", audio, self._context))

    # --- worker thread: all MLX work ---------------------------------------

    def _worker_loop(self) -> None:
        # Models load on the first item that needs them and unload after
        # idle_minutes with no items; each item restarts that wait.
        while True:
            try:
                kind, payload, context = self._clips.get(timeout=self._idle_seconds)
            except queue.Empty:
                # A long toggle recording keeps them: its clip is next.
                if self._models == "ready" and not self._recorder.recording:
                    self._unload_models()
                    callAfter(self._set_status, "idle")
                continue
            try:
                if kind == UNLOAD_ITEM:
                    if self._models == "ready" and not self._recorder.recording:
                        self._unload_models()
                    continue
                if kind in MODEL_ITEM_KINDS and not self._ensure_loaded(show_status=kind in ("load", "fix")):
                    continue
                if kind == "fix":
                    self._refix(payload)
                elif kind == "clip":
                    self._process(payload, context)
                elif kind == "api":
                    self._api_dictation(*payload, context)
            except Exception:
                log.exception("dictation failed")
                callAfter(notify, f"Dictation failed; see {LOG_PATH_DISPLAY}.")
            finally:
                # A clip queued behind this item keeps its "transcribing"
                # status, and an API dictation never touches it.
                if kind != "api" and not self._recorder.recording and self._clips.empty():
                    callAfter(self._set_status, self._resting_status())

    @staticmethod
    def _model_choices(config: dict) -> tuple:
        """What decides which models dictation loads."""
        dictation = config.get("dictation") or {}
        return (
            dictation.get("whisper_model") or config.get("whisper_model"),
            bool(dictation.get("cleanup", True)),
            dictation.get("cleanup_model"),
            config.get("language"),
        )

    def _settings_changed(self) -> None:
        """Apply Settings › Dictation choices live. Main thread."""
        try:
            config = effective_config()
        except SystemExit as e:
            log.warning("settings: ignoring change, config unreadable: %s", e)
            return
        old_models = self._model_choices(self._config)
        self._config = config
        dictation = config.get("dictation") or {}
        self._idle_seconds = 60 * float(dictation.get("idle_minutes", 15))
        self._app_context = bool(dictation.get("app_context", True))
        size = int(dictation.get("history_size", 20))
        if size != self._history.maxlen:
            self._history = deque(self._history, maxlen=size)
            self._rebuild_history()
        if self._model_choices(config) != old_models:
            self._clips.put((UNLOAD_ITEM, None, None))

    def _resting_status(self) -> str:
        return "ready" if self._models == "ready" else "idle"

    def _ensure_loaded(self, show_status: bool = False) -> bool:
        """Load the Whisper settings and the cleaner if they aren't loaded.
        Worker thread only. `show_status` shows "Loading models…" unless a
        recording is in progress. On failure, notifies, rolls back anything
        that did load and returns False; the next item retries."""
        from snoozy_scribe.dictation import pipeline

        if self._models == "ready":
            return True
        self._models = "loading"
        if show_status and not self._recorder.recording:
            callAfter(self._set_status, "loading")
        try:
            self._settings = pipeline.load_settings(self._config)
            pipeline.warm_up(self._settings)
            self._cleaner = load_cleaner(self._config)
            if self._cleaner is not None:
                self._cleaner.warm_up()
        except Exception:
            log.exception("model loading failed")
            self._unload_models()
            callAfter(notify, f"Couldn't load the models; see {LOG_PATH_DISPLAY}.")
            return False
        self._models = "ready"
        log.info("models ready")
        return True

    def _unload_models(self) -> None:
        """Drop the models and return their memory. Worker thread only."""
        from snoozy_scribe.dictation import pipeline

        # References go first so unload()'s gc and cache clear can free them.
        self._cleaner = None
        self._settings = None
        pipeline.unload()
        if self._models == "ready":
            log.info("models unloaded (idle)")
        self._models = "unloaded"

    def dictate_api(self, audio_path: Path, context: dict | None, cleanup: bool) -> concurrent.futures.Future:
        """Dictate an audio file for another app (the model server's
        /scribe/v1/dictations). Any thread. The future resolves to
        {"raw", "clean", "used_fallback"}, or fails with DictationUnavailable,
        BadAudio or AudioTooLong."""
        future: concurrent.futures.Future = concurrent.futures.Future()
        self._clips.put(("api", (audio_path, cleanup, future), context))
        return future

    def _api_dictation(self, audio_path: Path, cleanup: bool, future: concurrent.futures.Future, context) -> None:
        """Worker thread. Never pastes, adds to History or changes the status."""
        from snoozy_scribe.dictation import pipeline

        if not future.set_running_or_notify_cancel():
            return  # the client went away while it was queued
        try:
            if not self._ensure_loaded():
                future.set_exception(
                    DictationUnavailable(f"The dictation models couldn't be loaded; see {LOG_PATH_DISPLAY}.")
                )
                return
            try:
                audio = pipeline.decode_audio_file(audio_path)
            except Exception as e:
                future.set_exception(BadAudio(str(e)))
                return
            seconds = len(audio) / SAMPLE_RATE
            if seconds > API_MAX_SECONDS:
                future.set_exception(
                    AudioTooLong(f"The clip is {seconds:.0f} s long; dictation takes up to {API_MAX_SECONDS} s.")
                )
                return
            vocabs = self._vocab.current_vocabs()
            raw = pipeline.transcribe_clip(audio, vocabs, self._settings)
            clean, used_fallback = raw, False
            if cleanup and self._cleaner is not None and raw:
                clean, used_fallback = self._cleaner.clean(
                    raw, list(merge_vocabularies(vocabs)), context_line(context)
                )
        except Exception as e:
            log.exception("api dictation failed")
            future.set_exception(e)
            return
        log.info("api dictation %.1fs, context=%s, fallback=%s", seconds, context, used_fallback)
        future.set_result({"raw": raw, "clean": clean, "used_fallback": used_fallback})

    def _refix(self, raw: str) -> None:
        """Re-apply the (just updated) vocabulary and cleanup to an earlier raw text."""
        merged = merge_vocabularies(self._vocab.current_vocabs())
        raw = apply_vocabulary(raw, merged)
        clean = raw
        if self._cleaner is not None and raw:
            clean, _ = self._cleaner.clean(raw, list(merged))
        set_clipboard_text(clean)
        callAfter(notify, "Corrected text copied")

    def _process(self, audio, context: dict | None) -> None:
        from snoozy_scribe.dictation import pipeline

        vocabs = self._vocab.current_vocabs()
        raw = pipeline.transcribe_clip(audio, vocabs, self._settings)
        clean, used_fallback = raw, False
        if self._cleaner is not None and raw:
            clean, used_fallback = self._cleaner.clean(
                raw, list(merge_vocabularies(vocabs)), context_line(context)
            )
        log.info("dictated %.1fs into %s, fallback=%s", len(audio) / SAMPLE_RATE, context, used_fallback)
        if not clean:
            return
        callAfter(self._add_history, raw, clean, used_fallback)
        if secure_input_active():
            set_clipboard_text(clean)
            callAfter(notify, "Couldn't paste into a secure field. The text is on the clipboard.")
            return
        paste_text(clean)


def run_once(wav_path: str) -> None:
    """Run the dictation pipeline on a file with no UI, for testing."""
    import numpy as np

    from snoozy_scribe import whisper_stubs  # noqa: F401  (must precede mlx_whisper)
    from mlx_whisper.audio import load_audio

    from snoozy_scribe.dictation import pipeline

    paths.ensure_user_dirs()
    config = effective_config()
    settings = pipeline.load_settings(config)
    vocabs = VocabState(notify=print).current_vocabs()
    audio = np.array(load_audio(wav_path), dtype=np.float32)
    raw = pipeline.transcribe_clip(audio, vocabs, settings)
    print(f"RAW: {raw}")
    cleaner = load_cleaner(config)
    if cleaner is not None:
        clean, used_fallback = cleaner.clean(raw, list(merge_vocabularies(vocabs)))
        print(f"CLEAN: {clean}" + ("  (fallback used)" if used_fallback else ""))


def load_cleaner(config: dict):
    """The cleanup model, or None when `dictation.cleanup` is false."""
    from snoozy_scribe.dictation.cleanup import DEFAULT_CLEANUP_MODEL, Cleaner
    from snoozy_scribe.models import resolve_model_path

    dictation = config.get("dictation") or {}
    if not dictation.get("cleanup", True):
        return None
    return Cleaner(resolve_model_path(dictation.get("cleanup_model", DEFAULT_CLEANUP_MODEL)))


def main() -> None:
    from snoozy_scribe.tls import use_system_trust_store

    use_system_trust_store()
    parser = argparse.ArgumentParser(description=f"{identity.APP_NAME} menu-bar dictation app.")
    parser.add_argument("--once", metavar="WAV", help="Transcribe WAV with no UI and print the result")
    parser.add_argument(
        "--print-context", action="store_true", help="Wait 3 s, then print the frontmost app and window"
    )
    args = parser.parse_args()
    if args.print_context:
        import time

        time.sleep(3)
        print(frontmost_context())
        return
    if args.once:
        run_once(args.once)
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    # mlx_whisper opens a tqdm bar on every transcribe (even with verbose=None),
    # and tqdm's default lock includes a multiprocessing RLock. The app quits
    # through AppKit, which skips Python finalization, so that semaphore is
    # never unlinked and resource_tracker logs it as leaked. Nothing here uses
    # multiprocessing, so a thread lock is enough.
    import tqdm

    tqdm.tqdm.set_lock(threading.RLock())

    try:
        paths.ensure_user_dirs()
        config = effective_config()
        app = DictateApp(config)
    except (SystemExit, ValueError, OSError) as e:
        # ValueError: a bad or clashing hotkey string in config.yaml.
        # OSError: the Application Support folder couldn't be created or seeded.
        log.error("%s", e)
        rumps.alert(title=f"{identity.APP_NAME} can't start", message=str(e))
        sys.exit(1)
    app.run()


if __name__ == "__main__":
    main()
