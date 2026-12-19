"""Settings › Models: what's on this Mac, what's loaded now, memory, and
where models live.

"On this Mac" is the model library (model_library): every repo in the
shared Hugging Face cache plus the ones added by id, each with its kind,
download state and uses (model_library.used_by). "Recommended for this
Mac" lists the model_catalog picks that fit this Mac and aren't in the
library yet; downloading one adds it, and it moves up. The old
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

from snoozy_scribe import cocoa_ui, model_catalog, model_library, paths, settings_store
from snoozy_scribe import models as local_models
from snoozy_scribe.dictation.permissions import running_as_bundle
from snoozy_scribe.server import models
from snoozy_scribe.server.controller import ServerController
from snoozy_scribe.server.pool import MAX_ENGINES, SCRIBE_CHAT, SCRIBE_CLEANUP, SCRIBE_STT
from snoozy_scribe.settings_sections.controls import NumberField
from snoozy_scribe.settings_sections.general import show_in_finder, tilde
from snoozy_scribe.settings_sections.model_picker import (
    RECOMMENDED_TITLE,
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
KIND_TAGS = {model_library.SPEECH: "Speech", model_library.TEXT: "Text", model_library.VOICE: "Voice", None: "Other"}


def kind_tag(entry: model_library.Entry) -> str:
    """"Speech", "Text", "Text + images", "Voice" or "Other"."""
    if entry.kind == model_library.TEXT and entry.vision:
        return "Text + images"
    return KIND_TAGS[entry.kind]


def status_line(downloaded: bool, size: int | None, uses: list[str]) -> str:
    """A library row's status: "✓ 4.2 GB · Used by Dictation" or
    "Not downloaded · 1.6 GB · Not used"."""
    state = f"✓ {size_text(size)}" if downloaded else f"Not downloaded · {size_text(size)}"
    return f"{state} · " + (f"Used by {', '.join(uses)}" if uses else "Not used")
# Per-model unload choices (#219): minutes with their titles; "default",
# models.NEVER and models.PINNED are the other items.
IDLE_CHOICES = [
    (5, "After 5 minutes"),
    (15, "After 15 minutes"),
    (30, "After 30 minutes"),
    (60, "After 1 hour"),
    (240, "After 4 hours"),
]
IDLE_DEFAULT = "default"

# An engine row's label for each of Scribe's own models (#196, #204, #235).
SCRIBE_LABELS = {SCRIBE_CLEANUP: "Dictation cleanup", SCRIBE_STT: "Dictation speech", SCRIBE_CHAT: "Chat window"}

RECOMMENDED_HELP = (
    "Curated text models that fit this Mac's memory, for Chat and cleanup. "
    "Each uses the model's own recommended sampling."
)

FOLDER_HELP = (
    "Every model the app uses, shared with other MLX tools. Models already downloaded "
    "stay in the old folder when you choose another."
)


def idle_items(value) -> tuple[list[tuple[str, str]], str]:
    """An Unload popup's (title, key) items and the selected key for a
    stored value: Default (N min), the minutes, any other stored minutes,
    Never, Keep loaded."""
    items = [
        (f"Default ({idle_minutes_title(models.idle_minutes())})", IDLE_DEFAULT),
        *((title, f"{m:g}") for m, title in IDLE_CHOICES),
    ]
    key = idle_item_key(value)
    if key not in {k for _t, k in items} and key not in (models.NEVER, models.PINNED):
        items.append((f"After {key} minutes", key))
    items += [("Never", models.NEVER), ("Keep loaded", models.PINNED)]
    return items, key


def idle_from_key(key: str) -> float | str | None:
    """The stored value for an Unload popup item's key."""
    if key == IDLE_DEFAULT:
        return None
    if key in (models.NEVER, models.PINNED):
        return key
    value = float(key)
    return int(value) if value == int(value) else value


def idle_minutes_title(minutes: float) -> str:
    """"5 min", "1.5 min": the default's minutes in the Default item."""
    return f"{minutes:g} min"


def idle_item_key(value) -> str:
    """An Unload popup item's key for a stored value (None: default)."""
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


class ModelsSection:
    title = "Models"
    symbol = "cpu"

    def __init__(self, server: ServerController, status: ModelStatus) -> None:
        self._server = server
        self._status = status
        self._downloader = status.downloader
        self._targets: list = []
        self._listed_scan: dict | None = None
        self._sizes_seen = 0  # Hub sizes the rows last showed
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
        # Repos not in the cache yet still get their Hub size.
        status.watch(lambda: [e.repo for e in model_library.entries(status.cached_kinds()) if not e.cached])
        status.watch(lambda: [p.repo for p in model_catalog.fits()])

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

        self._library_rows: dict[str, dict] = {}
        self._recommended_rows: dict[str, AppKit.NSTextField] = {}
        self._add_warning = warning_line()
        self._cache_group = self._library_view()
        self._recommended_group = self._recommended_view()
        self._legacy_group = self._legacy_view()
        self._column = cocoa_ui.stack(
            [
                self._cache_group,
                self._recommended_group,
                self._loaded_group(),
                self._memory_group(),
                folder_group,
                self._legacy_group,
            ],
            spacing=cocoa_ui.SECTION_SPACING,
            fill=True,
        )
        for slot in self._engine_slots:
            cocoa_ui.set_row_hidden(slot["row"], True)
        # did_show(), which always follows build(), fills the folder and server state.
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
        return cocoa_ui.group(
            [
                cocoa_ui.row("Default: unload after", self._idle.field, cocoa_ui.label("minutes idle", secondary=True)),
                cocoa_ui.row(self._memory),
                cocoa_ui.row(self._allow),
            ],
            heading="Memory",
            help=f"Over {models.MEMORY_LIMIT:.0%} of RAM, models can't all stay loaded at once, so they unload each "
            "other or are refused, unless allowed. Each model's Unload sets its own time: Never keeps it in memory "
            "until you unload it, and Keep loaded starts it at once and never unloads it, while something uses it.",
        )

    def _library_view(self):
        """The "On this Mac" group from the last scan: every library entry,
        with an "Add model…" button beside the heading."""
        t = self._targets
        rows = []
        self._library_rows = {}
        scan = self._status.scan
        if scan is None:
            rows.append(cocoa_ui.row(cocoa_ui.label("Reading the cache…", secondary=True)))
        else:
            fitting = {p.repo for p in model_catalog.fits()}
            for entry in model_library.entries(self._status.cached_kinds()):
                rows.append(self._library_row(entry, recommended=entry.repo in fitting))
            if not rows:
                rows.append(cocoa_ui.row(cocoa_ui.label("No models yet.", secondary=True)))
        heading = AppKit.NSTextField.labelWithString_("On this Mac")
        heading.setFont_(AppKit.NSFont.systemFontOfSize_weight_(13, AppKit.NSFontWeightSemibold))
        self._add_button = cocoa_ui.button("Add model…", lambda _s: self._add_model(), t)
        header = cocoa_ui.row(heading, self._add_button)
        group = cocoa_ui.group(
            rows,
            help="Every model in the shared Hugging Face cache, the ones you added, and every model a feature "
            "uses, downloaded or not. Each feature picks from the models of the kind it needs.",
        )
        view = cocoa_ui.stack([header, self._add_warning[0], group], spacing=6)
        for part in (header, group):
            fill(part, view)
        return view

    def _entry_text(self, repo: str, tag_text: str):
        """A library row's name (the repo as its tooltip) over its tag, and
        its empty detail line."""
        name = cocoa_ui.label(short(repo))
        name.setLineBreakMode_(AppKit.NSLineBreakByTruncatingMiddle)
        name.setToolTip_(repo)
        tag = cocoa_ui.label(tag_text, size=11, secondary=True)
        top = cocoa_ui.stack([name, tag], vertical=False, spacing=6)
        detail = cocoa_ui.label("", size=12, secondary=True)
        detail.setFont_(AppKit.NSFont.monospacedDigitSystemFontOfSize_weight_(12, AppKit.NSFontWeightRegular))
        detail.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
        return top, detail

    def _download_button(self, fn):
        download = cocoa_ui.button("Download", fn, self._targets)
        download.setImage_(cocoa_ui.symbol("arrow.down.circle", 13))
        download.setImagePosition_(AppKit.NSImageLeading)
        download.setEnabled_(self._downloader.active_repo is None)
        return download

    def _library_row(self, entry: model_library.Entry, recommended: bool = False):
        t = self._targets
        repo = entry.repo
        status = self._status
        active = self._downloader.active_repo
        top, detail = self._entry_text(repo, kind_tag(entry) + (" · Recommended" if recommended else ""))
        controls = []
        download = self._download_button(lambda _s, r=repo: self._download(r))
        download.setHidden_(status.downloaded(repo) or repo == active)
        cancel = cocoa_ui.button("Cancel", lambda _s: self._downloader.cancel(), t)
        cancel.setHidden_(repo != active)
        controls += [cancel, download]
        unload = cocoa_ui.popup([], lambda sender, r=repo: self._idle_picked(r, sender), t, 150)
        unload.setToolTip_("When it unloads")
        self._fill_idle(unload, repo)
        controls.append(unload)
        trash = AppKit.NSButton.buttonWithImage_target_action_(cocoa_ui.symbol("trash", 14, f"Delete {repo}"), None, None)
        target = cocoa_ui.ActionTarget(lambda _s, r=repo: self._delete(r))
        t.append(target)
        trash.setTarget_(target)
        trash.setAction_("perform:")
        trash.setBordered_(False)
        trash.setContentTintColor_(AppKit.NSColor.secondaryLabelColor())
        trash.setToolTip_("Delete…")
        trash.setEnabled_(repo != active)
        controls.append(trash)
        self._library_rows[repo] = {"detail": detail, "entry": entry, "unload": unload}
        self._refresh_library_row(repo)
        return cocoa_ui.row(cocoa_ui.stack([top, detail], spacing=2), *controls)

    def _refresh_library_row(self, repo: str) -> None:
        with self._status.scan_kinds():
            row = self._library_rows.get(repo)
            if row is None:
                return
            status = self._status
            if repo == self._downloader.active_repo:
                done, total = self._downloader.progress
                text = f"Downloading {format_gb(done)} of {format_gb(total)}" if total else "Downloading…"
            else:
                downloaded = status.downloaded(repo)
                size = status.size_on_disk(repo) if downloaded else status.remote.get(repo, status.size_on_disk(repo))
                text = status_line(downloaded, size, model_library.used_by(repo))
                if row["entry"].refused:
                    text += f" · {row['entry'].refused}"
                elif not row["entry"].mlx:
                    text += " · not an MLX conversion"
            error = self._server.pin_error(repo) if models.model_idle(repo) == models.PINNED else None
            if error:
                text += f" · Couldn't keep it loaded: {error}"
            row["detail"].setStringValue_(text)
            row["detail"].setToolTip_(error)
            row["detail"].setTextColor_(
                AppKit.NSColor.systemOrangeColor() if error else AppKit.NSColor.secondaryLabelColor()
            )

    def _recommended_view(self):
        """The "Recommended for this Mac" group: the fitting catalog picks not
        in "On this Mac" (model_library.recommended_entries). An empty,
        hidden view before the first scan or when there are none."""
        self._recommended_rows = {}
        scan = self._status.scan
        entries = [] if scan is None else model_library.recommended_entries(self._status.cached_kinds())
        if not entries:
            view = AppKit.NSView.alloc().init()
            view.setHidden_(True)
            return view
        return cocoa_ui.group(
            [self._recommended_row(entry) for entry in entries], heading=RECOMMENDED_TITLE, help=RECOMMENDED_HELP
        )

    def _recommended_row(self, entry: model_library.Entry):
        repo = entry.repo
        uses = model_catalog.pick(repo).uses
        tag = kind_tag(entry) + (" · Chat and cleanup" if model_catalog.CLEANUP in uses else " · Chat")
        top, detail = self._entry_text(repo, tag)
        download = self._download_button(lambda _s, r=repo: self._download_pick(r))
        self._recommended_rows[repo] = detail
        self._refresh_recommended_row(repo)
        return cocoa_ui.row(cocoa_ui.stack([top, detail], spacing=2), download)

    def _refresh_recommended_row(self, repo: str) -> None:
        detail = self._recommended_rows.get(repo)
        if detail is not None:
            detail.setStringValue_("Not downloaded · " + size_text(self._status.remote.get(repo)))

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
            self._cache_group = self._replace(self._cache_group, self._library_view())
            self._recommended_group = self._replace(self._recommended_group, self._recommended_view())
        elif active is not None:
            self._refresh_library_row(active)  # download progress
        if len(self._status.remote) != self._sizes_seen:
            # Hub sizes land after the rows are built.
            self._sizes_seen = len(self._status.remote)
            for repo in self._library_rows:
                self._refresh_library_row(repo)
            for repo in self._recommended_rows:
                self._refresh_recommended_row(repo)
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
        self._refresh_idle()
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

    @staticmethod
    def _fill_idle(popup, repo: str) -> None:
        items, key = idle_items(models.model_idle(repo))
        popup.removeAllItems()
        for title, item_key in items:
            popup.addItemWithTitle_(title)
            popup.lastItem().setRepresentedObject_(item_key)
        popup.selectItemAtIndex_(popup.indexOfItemWithRepresentedObject_(key))

    def _refresh_idle(self) -> None:
        """The Unload popups (their Default item names the default minutes)."""
        for repo, row in self._library_rows.items():
            self._fill_idle(row["unload"], repo)
            self._refresh_library_row(repo)

    def _refresh_memory(self) -> None:
        with self._status.scan_kinds():
            status = self._status
            scan = status.scan
            if scan is None:
                self._memory.setStringValue_("Models in use: measuring…")
                return
            total, missing, unknown = 0, False, False
            for repo in model_library.models_in_use():
                if status.downloaded(repo):
                    total += status.size_on_disk(repo) or 0
                elif status.remote.get(repo) is not None:
                    total += status.remote[repo]
                    missing = True
                else:
                    unknown = True
            ram = scan["ram"]
            limit = ram * models.MEMORY_LIMIT
            text = f"Models in use: {format_gb(total)} of {format_gb(ram)} RAM (limit {format_gb(int(limit))})"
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
        models.update_server(lambda saved: saved.__setitem__("idle_minutes", minutes))
        self._refresh_idle()

    def _idle_picked(self, repo: str, popup) -> None:
        value = idle_from_key(popup.selectedItem().representedObject())
        if value != models.model_idle(repo):
            models.set_model_idle(repo, value)
            self._server.refresh_pins()
        self._refresh_library_row(repo)

    def _allow_changed(self) -> None:
        allowed = self._allow.state() == AppKit.NSControlStateValueOn

        def change(saved):
            saved["allow_over_memory"] = allowed

        models.update_server(change)
        self._refresh_memory()

    def _download_changed(self) -> None:
        active = self._downloader.active_repo
        if active != self._last_download:
            finished, self._last_download = self._last_download is not None and active is None, active
            if finished:
                self._server.refresh_pins()

    def _download(self, repo: str) -> None:
        if self._downloader.active_repo is None:
            set_warning(*self._add_warning, None)
            self._downloader.start(repo)

    def _download_pick(self, repo: str) -> None:
        """A Recommended row's Download: add the pick to the library, then
        download it; the rebuild moves it into "On this Mac"."""
        if self._downloader.active_repo is None:
            model_library.remember_pick(repo)
            self._download(repo)

    def _add_model(self) -> None:
        repo = cocoa_ui.text_entry_alert(
            "Add model",
            f"A Hugging Face repo id, such as {models.default_model('stt')}.",
            placeholder="owner/name",
            ok_title="Add",
            width=320,
        )
        if not repo:
            return
        set_warning(*self._add_warning, None)
        self._add_button.setTitle_("Checking…")
        self._add_button.setEnabled_(False)

        def work() -> None:
            try:
                found, error = model_library.inspect_remote(repo), None
            except model_library.CheckError as e:
                found, error = None, str(e)
            callAfter(self._add_checked, repo, found, error)

        threading.Thread(target=work, name="models-check", daemon=True).start()

    def _add_checked(self, repo: str, found, error: str | None) -> None:
        if error is None:
            _entry, error = model_library.accept(repo, *found)
        self._status.rescan()  # rebuilds the list and its button
        set_warning(*self._add_warning, error)

    def _delete(self, repo: str) -> None:
        if repo == self._downloader.active_repo:
            return
        uses = model_library.used_by(repo)
        message = f"This removes {repo} from the shared Hugging Face cache. Other apps that use it will need to download it again."
        if uses:
            message = (
                f"Used by {', '.join(uses)}. They keep this model and show it as not downloaded until you pick "
                "another or download it again. " + message
            )
        if not cocoa_ui.ask_yes_no(
            f"Delete {short(repo)}?", message, yes_title="Delete", no_title="Cancel", destructive=True
        ):
            return
        def work() -> None:
            # Its engine, if one runs, whether or not a role uses it (#165).
            self._server.stop_model(repo)
            try:
                models.delete_repo(repo)
                error = None
            except Exception as e:
                log.exception("settings: couldn't delete %s", repo)
                error = str(e)
            callAfter(self._deleted, repo, error)

        threading.Thread(target=work, name="models-delete", daemon=True).start()

    def _deleted(self, repo: str, error: str | None) -> None:
        if error:
            AppKit.NSApp.activateIgnoringOtherApps_(True)
            cocoa_ui.alert(f"Couldn't delete {short(repo)}", error)
        # Uses keep their setting (nothing is reassigned). A model a feature
        # still uses is listed again, as not downloaded, by
        # model_library.wanted_models (#199); one no feature uses disappears.
        model_library.forget(repo)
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
