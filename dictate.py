#!/usr/bin/env python3
"""snoozy-scribe menu-bar dictation app.

Hold the hotkey, speak, release: the clip is transcribed by Whisper and
cleaned up by a small local model (each on an engine child, #196, #204), and pasted into the frontmost app. See
docs/dictation.md.

Threads: rumps owns the main thread. The hotkey tap runs on its own thread
and only enqueues events. A control thread opens and closes the mic. One
worker thread runs the dictation pipeline (warm-up, Whisper, cleanup) so
it's serialized; the models themselves run in engine children. UI changes from other threads go through `callAfter`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import logging
import queue
import shutil
import sys
import threading
import time
from collections import deque
from pathlib import Path

import rumps
from PyObjCTools.AppHelper import callAfter

from snoozy_scribe import activity, identity, keep_awake, migrations, paths, settings_store
from snoozy_scribe.dictation import updater
from snoozy_scribe.dictation.appearance import AppearanceSettings
from snoozy_scribe.dictation.cleanup import CleanupUnavailable, warm_up_messages
from snoozy_scribe.dictation.context import context_line, frontmost_context
from snoozy_scribe.dictation.clipboard import copy_selection, paste_text, secure_input_active, set_clipboard_text
from snoozy_scribe.dictation.hotkey_bindings import DEFAULT_HOLD_KEY, HotkeyBindings, hotkey_dictation_enabled
from snoozy_scribe.dictation.hotkeys import HotkeyTap, menu_key_equivalent, parse_binding
from snoozy_scribe.dictation.menubar_glyph import MenuBarGlyph
from snoozy_scribe.dictation.permissions import all_granted, running_as_bundle
from snoozy_scribe.dictation.recorder import SAMPLE_RATE, Recorder
from snoozy_scribe.dictation.services import ServiceProvider
from snoozy_scribe.dictation.services import register as register_services
from snoozy_scribe.dictation.vocab_state import VocabState
from snoozy_scribe.server.controller import ServerController
from snoozy_scribe.server.errors import AudioTooLong, BadAudio, BadLanguage, DictationUnavailable
from snoozy_scribe.server.download import Downloader
from snoozy_scribe.server.pool import SCRIBE_CHAT, SCRIBE_CLEANUP, SCRIBE_OWNERS
from snoozy_scribe.config import ConfigError, setting
from snoozy_scribe.settings_store import effective_config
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
# loads them (a hotkey press, or wake or unlock with the payload
# "preload"). "api" items (dictations from other apps through the model
# server) load them too, but report a failure to their caller.
MODEL_ITEM_KINDS = {"clip", "fix", "load"}
# Toast text while a model loads, by kind: the model server's roles, the
# dictation models for a dictation, and their wake/unlock preload.
LOADING_TEXT = {
    "chat": "Loading chat model…",
    "stt": "Loading speech-to-text model…",
    "tts": "Loading text-to-speech model…",
    "dictation": "Loading dictation models…",
    "preload": "Loading dictation models…",
}
# The "cleanup is unavailable" notice shows at most once in this many seconds.
CLEANUP_NOTICE_SECONDS = 600
# Settings changed a model: drop the loaded ones so the next item loads the new ones.
UNLOAD_ITEM = "unload"
# Longest dictation the model server accepts: a long clip would hold up
# hotkey dictation queued behind it.
API_MAX_SECONDS = 300

APP_BUNDLE_ID = identity.BUNDLE_ID
# Shown in messages, with ~ for the home folder.
LOG_PATH_DISPLAY = f"~/{identity.LOG_PATH.relative_to(Path.home())}"

# Statuses that show the quill writing in the menu bar, as does any model
# activity (activity.MODELS: other apps' requests, Transcribe audio runs).
WRITING_STATUSES = {"loading", "recording", "transcribing"}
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
        # it is right after an "Add to Vocabulary" or "Fix Last Dictation…" dialog.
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


_KEY_HINT_MASKS = {
    "ctrl": "NSEventModifierFlagControl",
    "option": "NSEventModifierFlagOption",
    "shift": "NSEventModifierFlagShift",
    "cmd": "NSEventModifierFlagCommand",
}


def _key_hint(item, hint: tuple[str, list[str]] | None) -> None:
    """Set (or clear) a rumps item's key equivalent. Cosmetic: a status
    item's menu only handles key equivalents while it is open."""
    import AppKit

    menu_item = item._menuitem
    if hint is None:
        menu_item.setKeyEquivalent_("")
        menu_item.setKeyEquivalentModifierMask_(0)
        return
    key, mods = hint
    mask = 0
    for name in mods:
        mask |= getattr(AppKit, _KEY_HINT_MASKS[name])
    menu_item.setKeyEquivalent_(key)
    menu_item.setKeyEquivalentModifierMask_(mask)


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
        # No title: the feather image replaces rumps' name fallback before
        # the run loop starts (before_start runs after the status item exists).
        super().__init__(identity.APP_NAME, title=None, quit_button="Quit")
        self._config = config
        dictation = config.get("dictation") or {}
        # Theme and glass apply before any window or the pill exists.
        self._appearance = AppearanceSettings()
        self._glyph = MenuBarGlyph(self._appearance)
        rumps.events.before_start.register(lambda: self._glyph.attach(self._nsapp.nsstatusitem))
        activity.MODELS.add_listener(lambda: callAfter(self._refresh_glyph))
        # Hold off idle sleep while models work or a remote dictation runs.
        self._keep_awake = keep_awake.KeepAwake(
            [activity.MODELS, keep_awake.AWAKE],
            "transcribing or serving models",
            enabled=bool(setting(settings_store.effective_config_or_empty(), "keep_awake")),
        )
        self._keep_awake.attach()
        settings_store.add_listener(
            lambda: self._keep_awake.set_enabled(
                bool(setting(settings_store.effective_config_or_empty(), "keep_awake"))
            )
        )
        self._recorder = Recorder()
        self._vocab = VocabState(notify=lambda m: callAfter(notify, m))
        # Worker thread writes; others only read. "unloaded", "loading" or "ready".
        self._models = "unloaded"
        self._settings = None
        self._speech = None
        self._cleaner = None
        # Why the last _ensure_loaded failed, for an API caller; None: generic.
        self._load_error: str | None = None
        # time.monotonic() of the last "cleanup is unavailable" notice.
        self._cleanup_notice_at: float | None = None
        self._app_context = bool(setting(config, "app_context", "dictation"))
        self._context: dict | None = None
        # Newest first: dicts with raw, clean, used_fallback. Memory only.
        self._history: deque[dict] = deque(maxlen=int(setting(config, "history_size", "dictation")))
        self._history_serial = 0
        # Control thread only: None, "hold" or "toggle".
        self._mode: str | None = None
        self._vocab_names: list[str] | None = None
        settings_store.add_listener(self._settings_changed)

        self._status_item = rumps.MenuItem(STATUS_LABELS["idle"])
        self._history_menu = rumps.MenuItem("Recent Dictations")
        # Model server for other apps (snoozy_scribe/server/).
        self._server = ServerController(
            notify=notify, dictate=self.dictate_api, on_model_loading=self._model_loading
        )
        # Loading kinds whose start was shown, so each end matches its start.
        self._loading_shown: set[str] = set()
        # The worker item in progress's loading notice ("dictation" or
        # "preload"), or None; the kind each Scribe engine owner's load took;
        # and per kind, the loads in progress (a toast ends with its last).
        self._item_notice: str | None = None
        self._scribe_load_kinds: dict[str, str] = {}
        self._loading_counts: dict[str, int] = {}
        # Settings model downloads; one child process at a time.
        self._downloader = Downloader()
        self._dictate_item = rumps.MenuItem("Start Dictation", callback=lambda _s: self._control.put(("toggle", True)))
        # After the menu closes, so ⌘C reaches the app with the selection.
        self._add_selection_item = rumps.MenuItem(
            "Add Selection to Vocabulary", callback=lambda _s: self._after_menu(self._add_selection)
        )
        self.menu = [
            self._status_item,
            None,
            self._dictate_item,
            rumps.MenuItem("Fix Last Dictation…", callback=self._fix_last),
            self._add_selection_item,
            self._history_menu,
            None,
            # After the menu closes: showing it switches the activation policy.
            rumps.MenuItem("Transcribe Audio…", callback=lambda _s: self._after_menu(self._open_transcribe_window), key="t"),
            rumps.MenuItem("Chat…", callback=lambda _s: self._after_menu(self._open_chat_window), key="k"),
            rumps.MenuItem("Settings…", callback=lambda _s: self._after_menu(self._open_settings_window), key=","),
            None,
            *self._release_items(),
        ]
        self._rebuild_history()
        self._overlay = None
        self._toasts = None
        if dictation.get("overlay", True):
            from snoozy_scribe.dictation.overlay import Overlay, Toasts

            self._overlay = Overlay(level=lambda: self._recorder.level, settings=self._appearance)
            self._toasts = Toasts(settings=self._appearance)
            global _toast
            _toast = self._toasts.show_message
        else:
            init_notifications()
        # Hotkey events -> control thread (mic); clips -> worker thread (pipeline).
        self._control: queue.Queue = queue.Queue()
        self._clips: queue.Queue = queue.Queue()
        threading.Thread(target=self._control_loop, name="dictate-control", daemon=True).start()
        threading.Thread(target=self._worker_loop, name="dictate-worker", daemon=True).start()
        if speech_kept_loaded(config):
            # Speech set to Keep loaded: its engine is pinned; build the
            # clients now so the menu-bar glyph says ready from launch.
            self._clips.put(("load", "preload", None))
        # HotkeyBindings applies config.yaml's bindings before the tap starts.
        self._tap = HotkeyTap(
            parse_binding(DEFAULT_HOLD_KEY),
            on_hold_start=lambda: self._hotkey_event("start", None),
            on_hold_end=lambda valid: self._hotkey_event("stop", valid),
        )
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
        self._bindings.add_listener(self._refresh_key_hints)
        self._refresh_key_hints()
        self._tap.start()
        self._settings_window = None
        self._transcribe_window = None
        self._chat_window = None
        # Terminal runs skip this: their grants belong to Python, not the app.
        if running_as_bundle() and not all_granted():
            # NSApp isn't running until app.run(), so show on the first tick.
            self._after_menu(lambda: self._open_settings_window("General", anchor="Permissions"))
        if running_as_bundle():
            # Services route to the bundle named by Info.plist's NSPortName.
            self._services = ServiceProvider(should_be=lambda text: self._after_menu(lambda: self._should_be(text)))
            register_services(self._services)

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
        self._server.add_listener(self._refresh_status_item)
        self._server.launch()
        # Scribe's own cleanup and speech engines run in the server's pool
        # whatever the Access setting (#196, #204).
        self._apply_cleanup_engine()
        self._apply_speech_engine()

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
        self._status = status
        self._refresh_glyph()
        self._refresh_status_item()
        self._dictate_item.title = "Stop Dictation" if status == "recording" else "Start Dictation"
        if self._overlay is not None:
            if status == "recording":
                self._overlay.show_recording()
            elif status == "transcribing":
                self._overlay.show_transcribing()
            else:
                self._overlay.hide()

    def _refresh_glyph(self) -> None:
        status = getattr(self, "_status", "idle")
        self._glyph.set_writing(status in WRITING_STATUSES or activity.MODELS.active)

    def _refresh_status_item(self) -> None:
        label = STATUS_LABELS[getattr(self, "_status", "idle")]
        self._status_item.title = f"{label} · Server on" if self._server.running else label

    def _refresh_key_hints(self) -> None:
        """Show the toggle and add-selection hotkeys as menu shortcut hints."""
        for item, role in ((self._dictate_item, "toggle_hotkey"), (self._add_selection_item, "add_selection_hotkey")):
            _key_hint(item, menu_key_equivalent(self._bindings.binding(role)))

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
            return "Hotkeys need Accessibility first; see Settings… › General › Permissions."
        if self._mode is not None or getattr(self, "_status", "idle") not in ("idle", "ready", "loading"):
            return "Wait until dictation is idle before changing a hotkey."
        return None

    def _show_prompt(self, text: str) -> None:
        if self._toasts is not None:
            self._toasts.show_prompt(text)
        else:
            notify(text)

    def _model_loading(self, kind: str, started: bool) -> None:
        """A model of `kind` (a LOADING_TEXT key, or one of the pool's Scribe
        owners) started or finished loading. Main thread. Shows a toast for
        the load, or one notification when the overlay is off, if its Loading
        notices switch is on. Loads of one kind share a toast, which ends
        when the last of them does. The Chat window's loads (#235) are chat
        loads, whatever dictation is doing."""
        if kind == SCRIBE_CHAT:
            kind = "chat"
        elif kind in SCRIBE_OWNERS:
            # A Scribe engine (cleanup, speech) loads for the worker item in
            # progress (a dictation, or the wake/unlock preload); with none
            # it's a pin (launch, settings, crash restart) no one waits on
            # (#201). The start's kind also ends it.
            if started:
                self._scribe_load_kinds[kind] = self._item_notice or "preload"
                kind = self._scribe_load_kinds[kind]
            elif kind in self._scribe_load_kinds:
                kind = self._scribe_load_kinds.pop(kind)
            else:
                return
        count = self._loading_counts.get(kind, 0)
        if started:
            self._loading_counts[kind] = count + 1
            if count:
                return
        else:
            if count > 1:
                self._loading_counts[kind] = count - 1
                return
            self._loading_counts.pop(kind, None)
        if started:
            if not setting(self._config, f"loading_{kind}", "notifications"):
                return
            self._loading_shown.add(kind)
            if self._toasts is not None:
                self._toasts.show_loading(kind, LOADING_TEXT[kind])
            else:
                notify(LOADING_TEXT[kind])
        elif kind in self._loading_shown:
            self._loading_shown.discard(kind)
            if self._toasts is not None:
                self._toasts.end_loading(kind)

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
            notify("No vocabularies yet. Create one in Settings › Vocabulary first.")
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
        answer = self._ask("Add to Vocabulary", "Term, or  Term | misheard1, misheard2", default)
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

    def _should_be(self, heard: str) -> None:
        """Services › Should Be…: the selection is what Whisper heard; save
        what it should be, with the selection as a Misheard as variant."""
        answer = self._ask("Should Be", f"Heard as:\n{heard}\n\nWhat it should be:")
        if answer is None:
            return
        right, target = answer
        self._write_term(target, right, [heard])

    def _open_transcribe_window(self) -> None:
        # Created once and kept: closing it mid-run only hides it.
        if self._transcribe_window is None:
            from snoozy_scribe.transcribe_window import TranscribeWindow

            self._transcribe_window = TranscribeWindow(
                on_open_settings=lambda: self._open_settings_window("Transcription")
            )
        self._transcribe_window.show()

    def _open_chat_window(self) -> None:
        # Created once and kept, so the conversation survives closing it.
        if self._chat_window is None:
            from snoozy_scribe.chat_window import ChatWindow

            self._chat_window = ChatWindow(on_open_settings=lambda: self._open_settings_window("Sharing"))
        self._chat_window.show()

    def _open_settings_window(self, section: str | None = None, anchor: str | None = None) -> None:
        # Built on first open; kept, so sections keep their state.
        if self._settings_window is None:
            from snoozy_scribe.settings_sections.appearance import AppearanceSection
            from snoozy_scribe.settings_sections.chat import ChatSection
            from snoozy_scribe.settings_sections.dictation import DictationSection
            from snoozy_scribe.settings_sections.general import GeneralSection
            from snoozy_scribe.settings_sections.library import ModelsSection
            from snoozy_scribe.settings_sections.model_picker import ModelStatus
            from snoozy_scribe.settings_sections.sharing import SharingSection
            from snoozy_scribe.settings_sections.permissions import PermissionsSection
            from snoozy_scribe.settings_sections.transcription import TranscriptionSection
            from snoozy_scribe.settings_sections.vocabulary import VocabularySection
            from snoozy_scribe.settings_window import SettingsWindow

            status = ModelStatus(self._downloader)
            self._settings_window = SettingsWindow(
                [
                    GeneralSection(
                        on_check_updates=self._check_for_updates if self._updater is not None else None,
                        on_repair=(lambda: self._after_menu(self._repair)) if identity.IS_RELEASE else None,
                        permissions=PermissionsSection(
                            tap_active=lambda: self._tap.active, can_relaunch=running_as_bundle()
                        ),
                    ),
                    AppearanceSection(self._appearance),
                    DictationSection(
                        self._bindings, status, show_section=lambda name: self._settings_window.show(name)
                    ),
                    TranscriptionSection(
                        status,
                        open_transcribe=self._open_transcribe_window,
                        show_section=lambda name: self._settings_window.show(name),
                    ),
                    VocabularySection(),
                    ChatSection(self._server, status, show_section=lambda name: self._settings_window.show(name)),
                    ModelsSection(self._server, status),
                    SharingSection(self._server, status, show_section=lambda name: self._settings_window.show(name)),
                ],
                appearance=self._appearance,
            )
        self._settings_window.show(section, anchor)

    def _hotkey_dictation_on(self) -> bool:
        return hotkey_dictation_enabled()

    def _hotkey_event(self, kind: str, valid) -> None:
        """Hold and toggle hotkeys -> control thread, unless hotkey dictation
        is off. A recording already running can still be stopped, so turning
        the switch off mid-recording never leaves the mic on. Tap thread."""
        if self._hotkey_dictation_on() or self._mode is not None:
            self._control.put((kind, valid))

    def _preload(self) -> None:
        if self._hotkey_dictation_on() and self._models == "unloaded":
            log.info("preloading models (wake or unlock)")
            self._clips.put(("load", "preload", None))

    # --- model server (main thread) ---------------------------------------

    def _will_terminate(self) -> None:
        self._downloader.shutdown()
        # The gateway, then every engine, Scribe's own included.
        self._server.shutdown()
        self._keep_awake.detach()

    @staticmethod
    def _cleanup_choice(config: dict) -> str | None:
        """What decides Scribe's cleanup engine: its model, or None (off)."""
        from snoozy_scribe.models import dictation_models

        return dictation_models(config)[1]

    def _apply_cleanup_engine(self) -> None:
        """Tell the pool which model cleanup runs on, on a thread (a model
        set to Keep loaded is downloaded and warmed now; Settings › Models
        sets how long each model stays loaded)."""
        model = self._cleanup_choice(self._config)
        pool = self._server.pool

        def work() -> None:
            try:
                if model is not None and kept_loaded(model):
                    from snoozy_scribe.models import resolve_model_path

                    resolve_model_path(model)
                pool.keep_for_scribe(SCRIBE_CLEANUP, model, warm_messages=warm_up_messages)
            except Exception:
                log.exception("couldn't set up the cleanup engine")

        threading.Thread(target=work, name="cleanup-engine", daemon=True).start()

    @staticmethod
    def _speech_choice(config: dict) -> str:
        """What decides Scribe's speech engine: its model."""
        from snoozy_scribe.models import dictation_models

        return dictation_models(config)[0]

    def _apply_speech_engine(self) -> None:
        """Tell the pool which model dictation's speech runs on, on a thread
        (a model set to Keep loaded is downloaded and warmed now). A chosen
        model that can't be used gives the default (dictation_models)."""
        model = self._speech_choice(self._config)
        pool = self._server.pool

        def work() -> None:
            from snoozy_scribe.models import resolve_model_path
            from snoozy_scribe.server.pool import SCRIBE_STT

            try:
                if kept_loaded(model):
                    resolve_model_path(model)
                pool.keep_for_scribe(SCRIBE_STT, model)
            except Exception:
                log.exception("couldn't set up the speech engine")

        threading.Thread(target=work, name="speech-engine", daemon=True).start()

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

    # --- worker thread: the dictation pipeline -----------------------------

    def _worker_loop(self) -> None:
        # Models load on the first item that needs them and unload after the
        # speech model's idle time with no items (none on Never or Keep
        # loaded, Settings › Models); each item restarts that wait. Unloading only drops the clients and marks
        # them unloaded, so wake/unlock preloads again: the speech and
        # cleanup engines' lifetimes are the pool's (#196, #204).
        while True:
            try:
                kind, payload, context = self._clips.get(timeout=speech_idle_seconds(self._config))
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
                notice = "preload" if kind == "load" and payload == "preload" else "dictation"
                self._item_notice = notice
                if kind in MODEL_ITEM_KINDS and not self._ensure_loaded(
                    show_status=kind in ("load", "fix"), notice=notice
                ):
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
                self._item_notice = None
                # A clip queued behind this item keeps its "transcribing"
                # status, and an API dictation never touches it.
                if kind != "api" and not self._recorder.recording and self._clips.empty():
                    callAfter(self._set_status, self._resting_status())

    @staticmethod
    def _model_choices(config: dict) -> tuple:
        """What decides which models dictation loads."""
        from snoozy_scribe.models import dictation_models

        return (*dictation_models(config), config.get("language"))

    def _settings_changed(self) -> None:
        """Apply Settings › Dictation choices live. Main thread."""
        try:
            config = effective_config()
        except ConfigError as e:
            log.warning("settings: ignoring change, config unreadable: %s", e)
            return
        old_models = self._model_choices(self._config)
        old_cleanup = self._cleanup_choice(self._config)
        old_speech = self._speech_choice(self._config)
        self._config = config
        self._app_context = bool(setting(config, "app_context", "dictation"))
        size = int(setting(config, "history_size", "dictation"))
        if size != self._history.maxlen:
            self._history = deque(self._history, maxlen=size)
            self._rebuild_history()
        if self._model_choices(config) != old_models:
            self._clips.put((UNLOAD_ITEM, None, None))
        if self._cleanup_choice(config) != old_cleanup:
            self._apply_cleanup_engine()
        if self._speech_choice(config) != old_speech:
            self._apply_speech_engine()
            if speech_kept_loaded(config):
                # After any unload queued above; a no-op when ready.
                self._clips.put(("load", "preload", None))

    def _resting_status(self) -> str:
        return "ready" if self._models == "ready" else "idle"

    def _ensure_loaded(self, show_status: bool = False, notice: str | None = None) -> bool:
        """Load the settings, the speech client and the cleaner if they aren't
        loaded. Worker thread only. `show_status` shows "Loading models…"
        unless a recording is in progress. `notice` ("dictation", "preload"
        or None) is the loading toast's kind, shown while the load runs. On
        failure, notifies (and keeps the reason in `_load_error`), rolls back
        anything that did load and returns False; the next item retries."""
        import numpy as np

        from snoozy_scribe.dictation import pipeline
        from snoozy_scribe.dictation.speech import SpeechClient
        from snoozy_scribe.models import dictation_speech_notice, resolve_model_path

        if self._models == "ready":
            return True
        self._models = "loading"
        self._load_error = None
        if show_status and not self._recorder.recording:
            callAfter(self._set_status, "loading")
        if notice is not None:
            callAfter(self._model_loading, notice, True)
        try:
            self._settings = pipeline.load_settings(self._config)
            message = dictation_speech_notice(self._config)
            if message is not None:
                callAfter(notify, message)
            resolve_model_path(self._settings.speech_model)
            pipeline.warm_up(self._settings)
            self._speech = SpeechClient(self._server.pool, self._settings.speech_model)
            if not speech_kept_loaded(self._config):
                # A Keep loaded pin is warm already; otherwise load it now.
                silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
                self._speech.transcribe(silence, None, self._settings.language)
            self._cleaner = load_cleaner(self._config, self._server.pool)
            if self._cleaner is not None:
                self._cleaner.warm_up()
        except Exception:
            log.exception("model loading failed")
            self._unload_models()
            callAfter(notify, f"Couldn't load the models; see {LOG_PATH_DISPLAY}.")
            return False
        finally:
            if notice is not None:
                callAfter(self._model_loading, notice, False)
        self._models = "ready"
        log.info("models ready")
        return True

    def _unload_models(self) -> None:
        """Drop the speech and cleanup clients and mark the models unloaded,
        so the next item (or a wake/unlock preload) loads them again. Worker
        thread only. The engines stay: their lifetimes are the pool's (#196,
        #204)."""
        if self._speech is not None:
            self._speech.close()
        if self._cleaner is not None:
            self._cleaner.close()
        self._speech = None
        self._cleaner = None
        self._settings = None
        if self._models == "ready":
            log.info("models unloaded (idle)")
        self._models = "unloaded"

    def dictate_api(
        self,
        audio_path: Path,
        context: dict | None,
        cleanup: bool,
        language: str | None = None,
        client: str | None = None,
    ) -> concurrent.futures.Future:
        """Dictate an audio file for another app (the model server's
        /scribe/v1/dictations). Any thread. `language` (`auto` or a Whisper
        language code) overrides the configured one for this clip. `client`
        names the caller in the serving stats. The future
        resolves to {"raw", "clean", "used_fallback"}, or fails with
        DictationUnavailable, BadLanguage, BadAudio or AudioTooLong."""
        future: concurrent.futures.Future = concurrent.futures.Future()
        self._clips.put(("api", (audio_path, cleanup, language, client, future), context))
        return future

    def _api_dictation(
        self,
        audio_path: Path,
        cleanup: bool,
        language: str | None,
        client: str | None,
        future: concurrent.futures.Future,
        context,
    ) -> None:
        """Worker thread. Never pastes, adds to History or changes the status."""
        from snoozy_scribe.dictation import pipeline

        if not future.set_running_or_notify_cancel():
            return  # the client went away while it was queued
        try:
            if not self._ensure_loaded(notice="dictation"):
                future.set_exception(
                    DictationUnavailable(
                        self._load_error or f"The dictation models couldn't be loaded; see {LOG_PATH_DISPLAY}."
                    )
                )
                return
            settings = self._settings
            if language is not None:
                try:
                    settings = pipeline.with_language(settings, language)
                except ValueError as e:
                    future.set_exception(BadLanguage(str(e)))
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
            raw, clean, used_fallback = pipeline.transcribe_and_clean(
                audio,
                self._vocab.current_vocabs(),
                settings,
                self._speech,
                self._cleaner if cleanup else None,
                context_line(context),
                client=client or "unknown",
            )
        except Exception as e:
            log.exception("api dictation failed")
            future.set_exception(e)
            return
        # The app only: the window title can be an email subject or a document name.
        log.info("api dictation %.1fs, app=%s, fallback=%s", seconds, (context or {}).get("app"), used_fallback)
        future.set_result({"raw": raw, "clean": clean, "used_fallback": used_fallback})

    def _refix(self, raw: str) -> None:
        """Re-apply the (just updated) vocabulary and cleanup to an earlier raw text."""
        merged = merge_vocabularies(self._vocab.current_vocabs())
        raw = apply_vocabulary(raw, merged)
        clean = raw
        if self._cleaner is not None and raw:
            try:
                clean, _ = self._cleaner.clean(raw, list(merged))
            except CleanupUnavailable:
                self._cleanup_unavailable()
        set_clipboard_text(clean)
        callAfter(notify, "Corrected text copied")

    def _cleanup_unavailable(self) -> None:
        """Cleanup couldn't run, so raw text was pasted: say so, at most once
        per CLEANUP_NOTICE_SECONDS. Any thread."""
        now = time.monotonic()
        if self._cleanup_notice_at is not None and now - self._cleanup_notice_at < CLEANUP_NOTICE_SECONDS:
            return
        self._cleanup_notice_at = now
        callAfter(notify, f"Cleanup is unavailable; pasted the raw transcript. See {LOG_PATH_DISPLAY}.")

    def _process(self, audio, context: dict | None) -> None:
        from snoozy_scribe.dictation import pipeline

        raw, clean, used_fallback = pipeline.transcribe_and_clean(
            audio,
            self._vocab.current_vocabs(),
            self._settings,
            self._speech,
            self._cleaner,
            context_line(context),
            client="Scribe dictation",
            remote=False,
            on_cleanup_unavailable=self._cleanup_unavailable,
        )
        # The app only: the window title can be an email subject or a document name.
        log.info(
            "dictated %.1fs into %s, fallback=%s",
            len(audio) / SAMPLE_RATE,
            (context or {}).get("app"),
            used_fallback,
        )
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
    from snoozy_scribe.dictation import pipeline

    paths.ensure_user_dirs()
    migrations.run()
    try:
        config = effective_config()
    except ConfigError as e:
        sys.exit(f"error: {e}")
    from snoozy_scribe.dictation.speech import SpeechClient
    from snoozy_scribe.models import dictation_speech_notice, resolve_model_path

    settings = pipeline.load_settings(config)
    message = dictation_speech_notice(config)
    if message is not None:
        print(f"warning: {message}", file=sys.stderr)
    vocabs = VocabState(notify=print).current_vocabs()
    audio = pipeline.decode_audio_file(Path(wav_path))
    resolve_model_path(settings.speech_model)
    # Its own engine children on one private pool, stopped on the way out
    # (#196, #204).
    from snoozy_scribe.server.pool import Pool

    pool = Pool()
    speech = SpeechClient(pool, settings.speech_model)
    cleaner = None
    try:
        cleaner = load_cleaner(config, pool)
        raw, clean, used_fallback = pipeline.transcribe_and_clean(audio, vocabs, settings, speech, cleaner)
    finally:
        speech.close()
        if cleaner is not None:
            cleaner.close()
        pool.shutdown()
    print(f"RAW: {raw}")
    if cleaner is not None:
        print(f"CLEAN: {clean}" + ("  (fallback used)" if used_fallback else ""))


def kept_loaded(model: str) -> bool:
    """Whether `model` is set to Keep loaded in Settings › Models (#219)."""
    from snoozy_scribe.server import models

    return models.model_idle(model) == models.PINNED


def speech_kept_loaded(config: dict) -> bool:
    from snoozy_scribe.models import dictation_models

    return kept_loaded(dictation_models(config)[0])


def speech_idle_seconds(config: dict) -> float | None:
    """How long dictation keeps its clients after the last item: the speech
    model's own unload time; None for Never or Keep loaded."""
    from snoozy_scribe.models import dictation_models
    from snoozy_scribe.server import models

    return models.model_idle_timeout(dictation_models(config)[0])


def load_cleaner(config: dict, pool):
    """The cleanup model on `pool`'s engine for it, or None when
    `dictation.cleanup` is false. Downloads the model first if needed."""
    from snoozy_scribe.dictation.cleanup import Cleaner
    from snoozy_scribe.models import dictation_models, resolve_model_path

    repo = dictation_models(config)[1]
    if repo is None:
        return None
    resolve_model_path(repo)
    # The repo id, not the snapshot path: the same engine as a chat role on it.
    return Cleaner(pool, repo)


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
    # tqdm bars (model downloads; Whisper's, when dictation ran it
    # in-process before #204) use tqdm's default lock, which includes a
    # multiprocessing RLock. The app quits through AppKit, which skips Python
    # finalization, so that semaphore is never unlinked and resource_tracker
    # logs it as leaked. Nothing here uses multiprocessing, so a thread lock
    # is enough.
    import tqdm

    tqdm.tqdm.set_lock(threading.RLock())

    try:
        paths.ensure_user_dirs()
        migrations.run()
        config = effective_config()
        app = DictateApp(config)
    except (ConfigError, OSError) as e:
        # ConfigError: config.yaml isn't valid YAML or isn't a mapping.
        # OSError: the Application Support folder couldn't be created or seeded.
        message = f"error: {e}" if isinstance(e, ConfigError) else str(e)
        log.error("%s", message)
        rumps.alert(title=f"{identity.APP_NAME} can't start", message=message)
        sys.exit(1)
    app.run()


if __name__ == "__main__":
    main()
