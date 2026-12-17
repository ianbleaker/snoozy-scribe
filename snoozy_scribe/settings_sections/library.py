"""Settings › Models: what's on this Mac, what's loaded now, memory, and
where models live.

The downloaded-models list covers the whole shared Hugging Face cache, with
each repo's users (dictation, transcription, the server's roles). The old
data/models folder, still read as a fallback, is listed until deleted.
Loaded now lists the running engines (#165), one fixed row per possible
engine, read off the main thread every 5 s while shown. Scans, sizes and
deletes run on daemon threads; results come back through callAfter. Main
thread only, except where noted.
"""

from __future__ import annotations

import logging
import shutil
import threading

import AppKit
from PyObjCTools.AppHelper import callAfter

from snoozy_scribe import cocoa_ui, paths, settings_store
from snoozy_scribe import models as local_models
from snoozy_scribe.dictation.permissions import running_as_bundle
from snoozy_scribe.local_llm import DEFAULT_CLEANUP_MODEL
from snoozy_scribe.server import models
from snoozy_scribe.server.controller import ServerController
from snoozy_scribe.server.pool import MAX_ENGINES, SCRIBE_CLEANUP, SCRIBE_STT
from snoozy_scribe.settings_sections.controls import NumberField
from snoozy_scribe.settings_sections.general import show_in_finder, tilde
from snoozy_scribe.settings_sections.model_picker import (
    ModelStatus,
    fill,
    set_warning,
    short,
    size_text,
    warning_line,
)
from snoozy_scribe.sysutil import folder_bytes, format_gb

log = logging.getLogger(__name__)

ROLE_LABELS = {"chat": "Chat", "stt": "Speech to text", "tts": "Text to speech"}
SERVER_ROLE_LABELS = {"chat": "Server chat", "stt": "Server speech to text", "tts": "Server text to speech"}
IDLE_ROLE_LABELS = {"chat": "Chat model", "stt": "Speech-to-text model", "tts": "Text-to-speech model"}
# Per-role idle choices (#164): minutes with their titles; "default",
# models.NEVER and models.PINNED (#165) are the other items.
IDLE_CHOICES = [
    (5, "After 5 minutes"),
    (15, "After 15 minutes"),
    (30, "After 30 minutes"),
    (60, "After 1 hour"),
    (240, "After 4 hours"),
]
IDLE_DEFAULT = "default"

# An engine row's label for each of Scribe's own models (#196, #204).
SCRIBE_LABELS = {SCRIBE_CLEANUP: "Dictation cleanup", SCRIBE_STT: "Dictation speech"}

FOLDER_HELP = (
    "Every model the app uses, shared with other MLX tools. Models already downloaded "
    "stay in the old folder when you choose another."
)


def idle_minutes_title(minutes: float) -> str:
    """"5 min", "1.5 min": the default's minutes in the Default item."""
    return f"{minutes:g} min"


def idle_item_key(value) -> str:
    """A per-role idle popup item's key for a stored value (None: default)."""
    if value is None:
        return IDLE_DEFAULT
    if value in (models.NEVER, models.PINNED):
        return value
    return f"{float(value):g}"


def engine_detail(row: dict) -> str:
    """An engine row's secondary line: roles (and Scribe's own uses), state
    and memory (#165)."""
    labels = [ROLE_LABELS[role] for role in row["roles"]]
    labels += [SCRIBE_LABELS[owner] for owner in row.get("scribe", [])]
    roles = ", ".join(labels) or "no role"
    return f"{roles} · {row['state']} · {format_gb(row['memory_bytes'])}"


def model_users() -> dict[str, list[str]]:
    """Repo -> what uses it, from the effective config and the server roles."""
    config = settings_store.effective_config_or_empty()
    cleanup = config.get("transcript_cleanup") if isinstance(config.get("transcript_cleanup"), dict) else {}
    users: dict[str, list[str]] = {}

    def add(repo, label):
        if repo:
            users.setdefault(str(repo), []).append(label)

    dictation_whisper, dictation_cleanup = local_models.dictation_models(config)
    add(dictation_whisper, "Dictation")
    add(dictation_cleanup, "Dictation cleanup")
    add(local_models.transcription_model(config), "Transcription")
    add(cleanup.get("model", DEFAULT_CLEANUP_MODEL), "Transcript cleanup")
    for role in models.ROLES:
        add(models.assigned(role), SERVER_ROLE_LABELS[role])
    return users


class ModelsSection:
    title = "Models"
    symbol = "cpu"

    def __init__(self, server: ServerController, status: ModelStatus) -> None:
        self._server = server
        self._status = status
        self._downloader = status.downloader
        self._targets: list = []
        self._listed_scan: dict | None = None
        self._last_active: str | None = None
        self._legacy_size: int | None = None
        # Running engines (#165): refreshed every 5 s while shown, read off
        # the main thread, into one fixed row per possible engine.
        self._engines_repeater = cocoa_ui.Repeater(5.0, self._refresh_engines)
        self._engines_serial = 0
        self._engine_slots: list[dict] = []
        # A pinned role whose model was downloading pins once it lands (#165).
        self._last_download = self._downloader.active_repo
        self._downloader.add_listener(self._download_changed)

    # --- build ---------------------------------------------------------------

    def build(self):
        t = self._targets
        self._folder = cocoa_ui.label("", secondary=True)
        self._folder.setLineBreakMode_(AppKit.NSLineBreakByTruncatingMiddle)
        self._folder.setSelectable_(True)
        show = cocoa_ui.button("Show in Finder", lambda _s: show_in_finder(local_models.cache_dir()[0]), t)
        show.setImage_(cocoa_ui.symbol("folder", 13))
        show.setImagePosition_(AppKit.NSImageLeading)
        choose = cocoa_ui.button("Choose…", lambda _s: self._choose_model_folder(), t)
        folder_group = cocoa_ui.group(
            [cocoa_ui.row(self._folder, show, choose)],
            heading="Model folder",
            help=FOLDER_HELP,
        )
        self._folder_help = folder_group.arrangedSubviews()[-1]

        self._cache_group = self._cache_view()
        self._legacy_group = self._legacy_view()
        self._column = cocoa_ui.stack(
            [self._cache_group, self._loaded_group(), self._memory_group(), folder_group, self._legacy_group],
            spacing=cocoa_ui.SECTION_SPACING,
            fill=True,
        )
        for slot in self._engine_slots:
            cocoa_ui.set_row_hidden(slot["row"], True)
        self._refresh_folder()
        self._refresh_server()
        return self._column

    def _loaded_group(self):
        t = self._targets
        self._status_label = cocoa_ui.label("", secondary=True)
        self._unload = cocoa_ui.button("Unload models", lambda _s: self._server.unload(), t)
        # One row per running engine (at most MAX_ENGINES), filled by
        # _engines_loaded and hidden while unused.
        for _ in range(MAX_ENGINES):
            slot = {"model": None}
            slot["name"] = cocoa_ui.label("")
            slot["detail"] = cocoa_ui.label("", size=11, secondary=True)
            slot["kept"] = cocoa_ui.label("kept loaded", secondary=True)
            slot["unload"] = cocoa_ui.button(
                "Unload", lambda _s, slot=slot: slot["model"] and self._server.unload_model(slot["model"]), t
            )
            slot["row"] = cocoa_ui.row(
                cocoa_ui.stack([slot["name"], slot["detail"]], spacing=2), slot["kept"], slot["unload"]
            )
            self._engine_slots.append(slot)
        return cocoa_ui.group(
            [cocoa_ui.row(self._status_label, self._unload), *(slot["row"] for slot in self._engine_slots)],
            heading="Loaded now",
            help="Models load on first use. Engines Scribe uses itself, like dictation cleanup, run even "
            "while Sharing is closed to other apps.",
        )

    def _memory_group(self):
        t = self._targets
        self._memory = cocoa_ui.label("", secondary=True)
        self._memory.setFont_(AppKit.NSFont.monospacedDigitSystemFontOfSize_weight_(13, AppKit.NSFontWeightRegular))
        self._allow = cocoa_ui.checkbox("Allow loading anyway", lambda _s: self._allow_changed(), t)
        self._idle = NumberField(self._default_idle_changed, t, minimum=1, maximum=1440)
        self._role_idle = {
            role: cocoa_ui.popup([], lambda s, r=role: self._role_idle_picked(r, s), t, 200) for role in models.ROLES
        }
        # Why a pinned role's model couldn't be kept loaded (#165).
        self._pin_warnings = {role: warning_line() for role in models.ROLES}
        role_idle_rows = []
        for role, popup in self._role_idle.items():
            top = cocoa_ui.row(IDLE_ROLE_LABELS[role], popup)
            cell = cocoa_ui.stack([top, self._pin_warnings[role][0]], spacing=6)
            fill(top, cell)
            role_idle_rows.append(cell)
        return cocoa_ui.group(
            [
                cocoa_ui.row("Default: unload after", self._idle.field, cocoa_ui.label("minutes idle", secondary=True)),
                *role_idle_rows,
                cocoa_ui.row(self._memory),
                cocoa_ui.row(self._allow),
            ],
            heading="Memory",
            help=f"Over {models.MEMORY_LIMIT:.0%} of RAM, models can't all stay loaded at once, so they unload each "
            "other or are refused, unless allowed. A role set to Never keeps its model in memory until you unload it "
            "or turn the server off. A pinned model loads when the server starts and is never unloaded for memory "
            "or idleness.",
        )

    def _cache_view(self):
        """The "Downloaded models" group from the last scan."""
        rows = []
        scan = self._status.scan
        if scan is None:
            rows.append(cocoa_ui.row(cocoa_ui.label("Reading the cache…", secondary=True)))
        elif not scan["cached"]:
            rows.append(cocoa_ui.row(cocoa_ui.label("No models in the cache.", secondary=True)))
        else:
            active = self._downloader.active_repo
            users = model_users()
            for repo, size in scan["cached"]:
                name = cocoa_ui.label(repo)
                name.setLineBreakMode_(AppKit.NSLineBreakByTruncatingMiddle)
                used = ", ".join(users.get(repo, [])) or "not used"
                detail = cocoa_ui.label(f"{size_text(size)} · {used}", size=12, secondary=True)
                detail.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
                trash = AppKit.NSButton.buttonWithImage_target_action_(
                    cocoa_ui.symbol("trash", 14, f"Delete {repo}"), None, None
                )
                target = cocoa_ui.ActionTarget(lambda _s, r=repo: self._delete(r))
                self._targets.append(target)
                trash.setTarget_(target)
                trash.setAction_("perform:")
                trash.setBordered_(False)
                trash.setContentTintColor_(AppKit.NSColor.secondaryLabelColor())
                trash.setToolTip_("Delete…")
                trash.setEnabled_(repo != active)
                rows.append(cocoa_ui.row(cocoa_ui.stack([name, detail], spacing=2), trash))
        return cocoa_ui.group(rows, heading="Downloaded models", help="Every model in the shared Hugging Face cache.")

    def _legacy_view(self):
        """The old data/models folder: size, Show in Finder and (default path only) Delete."""
        legacy = local_models.legacy_model_dir()
        t = self._targets
        size = "measuring…" if self._legacy_size is None else size_text(self._legacy_size)
        text = cocoa_ui.label(f"{tilde(legacy)} · {size}", secondary=True)
        text.setLineBreakMode_(AppKit.NSLineBreakByTruncatingMiddle)
        controls = [text, cocoa_ui.button("Show in Finder", lambda _s: show_in_finder(legacy), t)]
        if legacy == paths.resolve(paths.DEFAULT_MODEL_DIR):
            controls.append(cocoa_ui.button("Delete…", lambda _s: self._delete_legacy(), t))
        view = cocoa_ui.group(
            [cocoa_ui.row(*controls)],
            heading="Old model folder",
            help="Models an older version downloaded. They are still used until this folder is deleted.",
        )
        view.setHidden_(not self._legacy_present())
        return view

    def _legacy_present(self) -> bool:
        legacy = local_models.legacy_model_dir()
        try:
            return legacy.is_dir() and any(p.name != ".DS_Store" for p in legacy.iterdir())
        except OSError:
            return False

    def _replace(self, old, new):
        index = list(self._column.arrangedSubviews()).index(old)
        self._column.insertArrangedSubview_atIndex_(new, index)
        fill(new, self._column)
        self._column.removeArrangedSubview_(old)
        old.removeFromSuperview()
        return new

    # --- shown / hidden ------------------------------------------------------

    def did_show(self) -> None:
        self._server.add_listener(self._refresh_server)
        self._status.add_listener(self._status_changed)
        self._refresh_folder()
        self._refresh_server()
        self._status.rescan()
        self._measure_legacy()
        self._engines_repeater.start()

    def did_hide(self) -> None:
        self._engines_repeater.stop()
        self._server.remove_listener(self._refresh_server)
        self._status.remove_listener(self._status_changed)

    def _status_changed(self) -> None:
        active = self._downloader.active_repo
        if active != self._last_active or self._status.scan is not self._listed_scan:
            self._last_active = active
            self._listed_scan = self._status.scan
            self._cache_group = self._replace(self._cache_group, self._cache_view())
        self._refresh_folder()
        self._refresh_memory()

    def _measure_legacy(self) -> None:
        if not self._legacy_present():
            self._legacy_group.setHidden_(True)
            return

        def work() -> None:
            size = folder_bytes(local_models.legacy_model_dir())
            callAfter(self._legacy_measured, size)

        threading.Thread(target=work, name="legacy-size", daemon=True).start()

    def _legacy_measured(self, size: int) -> None:
        self._legacy_size = size
        self._legacy_group = self._replace(self._legacy_group, self._legacy_view())

    # --- refreshing ----------------------------------------------------------

    def _refresh_server(self) -> None:
        self._idle.set_value(models.idle_minutes())
        self._refresh_role_idle()
        self._refresh_memory()
        self._status_label.setStringValue_(self._server.status_label())
        self._refresh_engines()

    def _refresh_folder(self) -> None:
        directory, source = local_models.cache_dir()
        self._folder.setStringValue_(tilde(directory))
        # Say where an inherited folder comes from; a chosen one needs no note.
        origin = f" From {source}." if source in ("HF_HUB_CACHE", "HF_HOME") else ""
        self._folder_help.setStringValue_(FOLDER_HELP + origin)

    def _refresh_engines(self) -> None:
        """Main thread: read the running engines on a worker (#165)."""
        self._engines_serial += 1
        serial = self._engines_serial

        def work() -> None:
            try:
                rows = self._server.engines()
            except Exception:
                log.exception("models: couldn't read the running engines")
                return
            callAfter(self._engines_loaded, serial, rows)

        threading.Thread(target=work, name="engines-read", daemon=True).start()

    def _engines_loaded(self, serial: int, rows: list[dict]) -> None:
        if serial != self._engines_serial:
            return
        for index, slot in enumerate(self._engine_slots):
            row = rows[index] if index < len(rows) else None
            slot["model"] = row["model"] if row else None
            cocoa_ui.set_row_hidden(slot["row"], row is None)
            if row is None:
                continue
            slot["name"].setStringValue_(short(row["model"]))
            slot["name"].setToolTip_(row["model"])
            slot["detail"].setStringValue_(engine_detail(row))
            slot["kept"].setHidden_(not row["pinned"])
            slot["unload"].setHidden_(row["pinned"])
        # "Unload models" stops the unpinned engines: hidden when there are none.
        self._unload.setHidden_(not any(not row["pinned"] for row in rows))
        self._status_label.setStringValue_(self._server.status_label())

    def _refresh_role_idle(self) -> None:
        default = idle_minutes_title(models.idle_minutes())
        for role, popup in self._role_idle.items():
            value = models.role_idle_minutes(role)
            items = [(f"Default ({default})", IDLE_DEFAULT), *((title, str(m)) for m, title in IDLE_CHOICES)]
            key = idle_item_key(value)
            if key not in {k for _t, k in items} and key not in (models.NEVER, models.PINNED):
                items.append((f"After {key} minutes", key))
            items.append(("Never", models.NEVER))
            items.append(("Keep loaded (pinned)", models.PINNED))
            popup.removeAllItems()
            for title, item_key in items:
                popup.addItemWithTitle_(title)
                popup.lastItem().setRepresentedObject_(item_key)
            popup.selectItemAtIndex_(popup.indexOfItemWithRepresentedObject_(key))
            error = self._server.pin_error(role) if key == models.PINNED else None
            line, text = self._pin_warnings[role]
            set_warning(line, text, f"Couldn't keep it loaded: {error}" if error else None)
            text.setToolTip_(error)

    def _refresh_memory(self) -> None:
        status = self._status
        scan = status.scan
        if scan is None:
            self._memory.setStringValue_("Assigned models: measuring…")
            return
        total, missing, unknown = 0, False, False
        enabled = [role for role in models.ROLES if models.endpoint_enabled(role)]
        for repo in dict.fromkeys(r for r in (models.assigned(role) for role in enabled) if r):
            if status.downloaded(repo):
                total += status.size_on_disk(repo) or 0
            elif status.remote.get(repo) is not None:
                total += status.remote[repo]
                missing = True
            else:
                unknown = True
        ram = scan["ram"]
        limit = ram * models.MEMORY_LIMIT
        text = f"Assigned models: {format_gb(total)} of {format_gb(ram)} RAM (limit {format_gb(int(limit))})"
        if missing:
            text += ", incl. not downloaded"
        if unknown:
            text += ", some size unknown"
        over = total > limit
        self._memory.setStringValue_(text)
        self._memory.setTextColor_(
            AppKit.NSColor.systemOrangeColor() if over else AppKit.NSColor.secondaryLabelColor()
        )
        allowed = models.allow_over_memory()
        self._allow.setState_(AppKit.NSControlStateValueOn if allowed else AppKit.NSControlStateValueOff)
        self._allow.setEnabled_(over or allowed)

    # --- actions -------------------------------------------------------------

    def _choose_model_folder(self) -> None:
        chosen = cocoa_ui.choose_path(directories=True, initial_dir=str(local_models.cache_dir()[0]))
        if not chosen:
            return
        settings_store.set_override("model_cache_dir", tilde(chosen))
        self._refresh_folder()
        # The model libraries fix their cache path when they load.
        if not running_as_bundle():
            cocoa_ui.alert("Restart to use the new folder", "Quit and start the app again to use the new model folder.")
        elif cocoa_ui.ask_yes_no("Relaunch", "Relaunch now to use the new model folder?"):
            cocoa_ui.relaunch()

    def _default_idle_changed(self, minutes) -> None:
        models.update_server_state(lambda saved: saved.__setitem__("idle_minutes", minutes))
        self._refresh_role_idle()

    def _role_idle_picked(self, role: str, popup) -> None:
        key = popup.selectedItem().representedObject()
        if key == IDLE_DEFAULT:
            value = None
        elif key in (models.NEVER, models.PINNED):
            value = key
        else:
            value = float(key)
            value = int(value) if value == int(value) else value
        if value != models.role_idle_minutes(role):
            models.set_role_idle_minutes(role, value)
            self._server.refresh_pins()
        self._refresh_role_idle()

    def _allow_changed(self) -> None:
        allowed = self._allow.state() == AppKit.NSControlStateValueOn

        def change(saved):
            saved["allow_over_memory"] = allowed

        models.update_server_state(change)
        self._refresh_memory()

    def _download_changed(self) -> None:
        active = self._downloader.active_repo
        if active != self._last_download:
            finished, self._last_download = self._last_download is not None and active is None, active
            if finished:
                self._server.refresh_pins()

    def _delete(self, repo: str) -> None:
        if repo == self._downloader.active_repo:
            return
        if not cocoa_ui.ask_yes_no(
            f"Delete {short(repo)}?",
            f"This removes {repo} from the shared Hugging Face cache. Other apps that use it will need to download it again.",
            yes_title="Delete",
            no_title="Cancel",
            destructive=True,
        ):
            return
        assigned_roles = [role for role in models.ROLES if models.assigned(role) == repo]

        def work() -> None:
            # Its engine, if one runs, whether or not a role uses it (#165).
            self._server.stop_model(repo)
            try:
                models.delete_repo(repo)
                error = None
            except Exception as e:
                log.exception("settings: couldn't delete %s", repo)
                error = str(e)
            callAfter(self._deleted, repo, assigned_roles, error)

        threading.Thread(target=work, name="models-delete", daemon=True).start()

    def _deleted(self, repo: str, assigned_roles: list[str], error: str | None) -> None:
        if error:
            AppKit.NSApp.activateIgnoringOtherApps_(True)
            cocoa_ui.alert(f"Couldn't delete {short(repo)}", error)

        def change(saved: dict) -> None:
            added = saved.get("added")
            if isinstance(added, dict):
                for role, repos in list(added.items()):
                    if isinstance(repos, list):
                        added[role] = [r for r in repos if r != repo]
            assigned = saved.get("models")
            if isinstance(assigned, dict):
                for role in assigned_roles:
                    if repo != models.default_model(role):
                        assigned.pop(role, None)

        models.update_server_state(change)
        self._status.forget(repo)
        self._status.rescan()

    def _delete_legacy(self) -> None:
        legacy = local_models.legacy_model_dir()
        if legacy != paths.resolve(paths.DEFAULT_MODEL_DIR):
            return
        if not cocoa_ui.ask_yes_no(
            "Delete the old model folder?",
            "Models not yet in the shared cache will download again on next use.",
            yes_title="Delete",
            no_title="Cancel",
            destructive=True,
        ):
            return

        def work() -> None:
            shutil.rmtree(legacy, ignore_errors=True)
            callAfter(self._legacy_deleted)

        threading.Thread(target=work, name="legacy-delete", daemon=True).start()

    def _legacy_deleted(self) -> None:
        self._legacy_group.setHidden_(True)
        self._status.rescan()
