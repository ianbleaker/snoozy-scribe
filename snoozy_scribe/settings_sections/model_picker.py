"""A model picker row shared by Settings sections, and the download state behind it.

`ModelStatus` knows which repos are downloaded (in the shared hub cache, or
in the legacy data/models folder), their sizes on disk and on the Hub, and
the downloader's progress. One instance serves every picker: scans and Hub
lookups run on daemon threads and land on the main thread through
callAfter, then every listener refreshes.

`ModelPickerRow` is one model choice: a popup of repos, the download state,
Download/Cancel and "Reset to default". Each picker is parameterised by
callbacks and the kind of model it needs, so the server roles, the
dictation and transcription Whisper models and both cleanup models share
one implementation. Its menu ends with "Add <kind> model…", which checks a
repo on the Hub (model_library) and refuses one of the wrong kind, and
"Manage in Models…". Main thread only, except where noted.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Callable

import AppKit
from PyObjCTools.AppHelper import callAfter

from snoozy_scribe import cocoa_ui, model_catalog, model_library
from snoozy_scribe import models as local_models
from snoozy_scribe.listeners import Listeners
from snoozy_scribe.server import models
from snoozy_scribe.server.download import Downloader
from snoozy_scribe.sysutil import format_gb

log = logging.getLogger(__name__)

NONE_ITEM = "__none__"
ADD_ITEM = "__add__"
MANAGE_ITEM = "__manage__"
POPUP_WIDTH = 280
RECOMMENDED_TITLE = "Recommended for this Mac"


def size_text(n: int | None) -> str:
    if n is None:
        return "size unknown"
    if n < 1024**3:
        return f"{n / 1024**2:.0f} MB"
    return format_gb(n)


def short(repo: str) -> str:
    return repo.split("/", 1)[-1]


def fill(view, container) -> None:
    view.setTranslatesAutoresizingMaskIntoConstraints_(False)
    view.leadingAnchor().constraintEqualToAnchor_(container.leadingAnchor()).setActive_(True)
    view.trailingAnchor().constraintEqualToAnchor_(container.trailingAnchor()).setActive_(True)


def warning_line():
    """An inline warning: triangle symbol plus orange secondary-size text, hidden until set."""
    icon = AppKit.NSImageView.imageViewWithImage_(cocoa_ui.symbol("exclamationmark.triangle.fill", 11, "Warning"))
    icon.setContentTintColor_(AppKit.NSColor.systemOrangeColor())
    text = cocoa_ui.label("", size=11)
    text.setTextColor_(AppKit.NSColor.systemOrangeColor())
    text.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
    line = cocoa_ui.stack([icon, text], vertical=False, spacing=4)
    line.setHidden_(True)
    return line, text


def set_warning(line, text, message: str | None) -> None:
    text.setStringValue_(message or "")
    line.setHidden_(not message)


class ModelStatus:
    """Download state of every repo a picker shows, shared across Settings."""

    def __init__(self, downloader: Downloader) -> None:
        self.downloader = downloader
        # From the last scan (None until the first one lands): see _scan_worker.
        self.scan: dict | None = None
        self.remote: dict[str, int | None] = {}  # Hub sizes fetched this session
        self._fetching: set[str] = set()
        self._serial = 0
        self._watchers: list[Callable[[], list[str]]] = []
        self._listeners = Listeners()
        self._last_active: str | None = None
        downloader.add_listener(self._download_changed)

    def watch(self, wanted: Callable[[], list[str]]) -> None:
        """Track the repos `wanted()` returns (called on the main thread)."""
        self._watchers.append(wanted)

    def add_listener(self, fn: Callable[[], None]) -> None:
        self._listeners.add(fn)

    def remove_listener(self, fn: Callable[[], None]) -> None:
        self._listeners.remove(fn)

    def _changed(self) -> None:
        self._listeners.notify()

    # --- queries (main thread) -------------------------------------------------

    def downloaded(self, repo: str | None) -> bool:
        return bool(repo) and self.scan is not None and repo in self.scan["local"]

    def in_legacy_folder(self, repo: str | None) -> bool:
        return bool(repo) and self.scan is not None and self.scan["local"].get(repo) == "legacy"

    def size_on_disk(self, repo: str) -> int | None:
        return self.scan["sizes"].get(repo) if self.scan else None

    def cached_ids(self) -> list[str]:
        return [repo for repo, _size in self.scan["cached"]] if self.scan else []

    def cached_kinds(self) -> dict:
        """Cached repo -> its model_library.Kind, classified by the last scan."""
        return self.scan["kinds"] if self.scan else {}

    def scan_kinds(self):
        """While a scan exists, resolve models from its kinds, so callers read
        no model files; before the first scan, read them as usual."""
        if self.scan is None:
            return contextlib.nullcontext()
        return model_library.scan_kinds(self.cached_kinds())

    # --- scanning (worker thread, results on the main thread) -------------------

    def rescan(self) -> None:
        self._serial += 1
        with self.scan_kinds():  # pickers' defaults check kinds
            wanted = list(dict.fromkeys(r for fn in self._watchers for r in fn() if r))
        threading.Thread(target=self._scan_worker, args=(self._serial, wanted), name="models-scan", daemon=True).start()

    def _scan_worker(self, serial: int, wanted: list[str]) -> None:
        try:
            cached = [(repo.repo_id, repo.size_on_disk) for repo in models.cached_repos()]
            legacy_dir = local_models.legacy_model_dir()
            local: dict[str, str] = {}
            for repo in dict.fromkeys([*wanted, *(r for r, _s in cached)]):
                if models.is_downloading(repo):
                    continue
                path = local_models.local_model_path(repo)
                if path is not None:
                    local[repo] = "legacy" if path.is_relative_to(legacy_dir) else "cache"
            scan = {
                "cached": cached,
                "kinds": {repo: model_library.inspect_cached(repo) for repo, _size in cached},
                "sizes": dict(cached),
                "local": local,
                "wanted": wanted,
                "ram": models.ram_bytes(),
                "cache_dir": local_models.cache_dir(),
                "legacy_dir": legacy_dir,
            }
        except Exception:
            log.exception("models: cache scan failed")
            return
        callAfter(self._scanned, serial, scan)

    def _scanned(self, serial: int, scan: dict) -> None:
        if serial != self._serial:
            return
        self.scan = scan
        self._changed()
        for repo in scan["wanted"]:
            if repo in scan["local"] or repo in self.remote or repo in self._fetching:
                continue
            self._fetching.add(repo)
            threading.Thread(target=self._fetch_size, args=(repo,), name="models-size", daemon=True).start()

    def _fetch_size(self, repo: str) -> None:
        size = models.remote_size(repo)
        callAfter(self._size_fetched, repo, size)

    def _size_fetched(self, repo: str, size: int | None) -> None:
        self._fetching.discard(repo)
        self.remote[repo] = size
        self._changed()

    def _download_changed(self) -> None:
        active = self.downloader.active_repo
        if active != self._last_active:
            self._last_active = active
            if active is None:
                self.rescan()  # finished, failed or cancelled
        self._changed()

    def forget(self, repo: str) -> None:
        self.remote.pop(repo, None)


class ModelPickerRow:
    """One model choice: popup, download state, Download/Cancel and Reset.

    `choices()` lists the repos to offer, `current()` the chosen one (None
    when `allow_none` and the user chose None), `default()` the repo Reset
    returns to, `has_override()` whether Reset has anything to undo,
    `on_pick(repo | None)` saves a choice and `on_reset()` clears it.
    `kind` is the model_library kind the picker needs (Whisper only with
    `whisper`): "Add <kind> model…" adds a repo of that kind to the library
    and picks it. `reveal_models()` shows Settings › Models.
    `recommended` is a model_catalog use (CHAT or CLEANUP): the menu then
    lists the catalog picks for that use that fit this Mac under a
    "Recommended for this Mac" header, each once, after the user's models.
    Picking one adds it to the library (no download).
    """

    def __init__(
        self,
        label: str,
        status: ModelStatus,
        targets: list,
        *,
        choices: Callable[[], list[str]],
        current: Callable[[], str | None],
        default: Callable[[], str],
        has_override: Callable[[], bool],
        on_pick: Callable[[str | None], None],
        on_reset: Callable[[], None],
        kind: str,
        whisper: bool = False,
        reveal_models: Callable[[], None] | None = None,
        allow_none: bool = False,
        none_text: str = "No model: requests for this role are refused.",
        switch: tuple[Callable[[], bool], Callable[[bool], None]] | None = None,
        recommended: str | None = None,
    ) -> None:
        self.label = label
        self.status = status
        self._choices = choices
        self._current = current
        self._default = default
        self._has_override = has_override
        self._on_pick = on_pick
        self._on_reset = on_reset
        self._kind = kind
        self._whisper = whisper
        self._reveal_models = reveal_models
        self._allow_none = allow_none
        self._none_text = none_text
        self._error_repo: str | None = None
        self._switch = switch
        self._recommended = recommended
        status.watch(lambda: [*self._choices(), *self._recommended_repos(), self._current() or ""])

        self.popup = cocoa_ui.popup([], lambda _s: self._picked(), targets, POPUP_WIDTH)
        self.popup.setTranslatesAutoresizingMaskIntoConstraints_(False)
        self.popup.widthAnchor().constraintEqualToConstant_(POPUP_WIDTH).setActive_(True)

        self.state = cocoa_ui.label("", size=12, secondary=True)
        self.state.setFont_(AppKit.NSFont.monospacedDigitSystemFontOfSize_weight_(12, AppKit.NSFontWeightRegular))
        self.download = cocoa_ui.button("Download", lambda _s: self._download(), targets)
        self.download.setImage_(cocoa_ui.symbol("arrow.down.circle", 13))
        self.download.setImagePosition_(AppKit.NSImageLeading)
        self.progress = AppKit.NSProgressIndicator.alloc().init()
        self.progress.setStyle_(AppKit.NSProgressIndicatorStyleBar)
        self.progress.setIndeterminate_(False)
        self.progress.setMinValue_(0)
        self.progress.setMaxValue_(1)
        self.progress.setTranslatesAutoresizingMaskIntoConstraints_(False)
        self.progress.widthAnchor().constraintEqualToConstant_(140).setActive_(True)
        self.cancel = cocoa_ui.button("Cancel", lambda _s: status.downloader.cancel(), targets)
        self.reset = cocoa_ui.button("Reset to default", lambda _s: self._reset(), targets)
        self.warning, self.warning_text = warning_line()

        # With `switch` (is_on, set_on), the label is a checkbox turning the
        # whole row (a server endpoint) on or off.
        self.checkbox = None
        if switch is not None:
            self.checkbox = cocoa_ui.checkbox(
                label, lambda s: (switch[1](s.state() == AppKit.NSControlStateValueOn), self.refresh()), targets
            )
        self.top = cocoa_ui.row(self.checkbox if self.checkbox is not None else label, self.popup)
        bottom = cocoa_ui.row(self.state, self.progress, self.cancel, self.download, self.reset)
        self.view = cocoa_ui.stack([self.top, bottom, self.warning], spacing=6)
        fill(self.top, self.view)
        fill(bottom, self.view)

    def _dim(self, enabled: bool) -> None:
        """Dim the row's controls (a turned-off server endpoint), not its checkbox."""
        for control in (self.popup, self.download, self.reset):
            control.setEnabled_(enabled)
        for view in (self.popup, self.state, self.progress, self.cancel, self.download, self.reset):
            view.setAlphaValue_(1.0 if enabled else 0.5)

    # --- refreshing -------------------------------------------------------------

    def _entry_title(self, repo: str, default: str) -> str:
        title = short(repo) + (" (default)" if repo == default else "")
        if self.status.scan is None:
            return title
        if self.status.downloaded(repo):
            return f"{title}  ✓"
        if repo in self.status.remote:
            return f"{title}  {size_text(self.status.remote[repo])}"
        return title

    def _recommended_repos(self) -> list[str]:
        return model_catalog.recommended(self._recommended) if self._recommended else []

    def _add_header(self, menu, title: str) -> None:
        if AppKit.NSMenuItem.respondsToSelector_("sectionHeaderWithTitle:"):
            menu.addItem_(AppKit.NSMenuItem.sectionHeaderWithTitle_(title))
            return
        # Before macOS 14: a plain item, disabled so it can't be picked.
        self.popup.setAutoenablesItems_(False)
        header = menu.addItemWithTitle_action_keyEquivalent_(title, None, "")
        header.setEnabled_(False)

    def refresh(self) -> None:
        status = self.status
        scan = status.scan
        active = status.downloader.active_repo
        current = self._current()
        default = self._default()
        picks = self._recommended_repos()
        choices = [repo for repo in dict.fromkeys([*self._choices(), default]) if repo not in picks]
        if current and current not in choices and current not in picks:
            choices.append(current)  # set in config.yaml or by an older version
        popup = self.popup
        popup.removeAllItems()
        menu = popup.menu()

        def add_repo(repo: str) -> None:
            item = menu.addItemWithTitle_action_keyEquivalent_(self._entry_title(repo, default), None, "")
            item.setRepresentedObject_(repo)
            item.setToolTip_(repo)

        for repo in choices:
            add_repo(repo)
        if picks:
            self._add_header(menu, RECOMMENDED_TITLE)
            for repo in picks:
                add_repo(repo)
        menu.addItem_(AppKit.NSMenuItem.separatorItem())
        if self._allow_none:
            none_item = menu.addItemWithTitle_action_keyEquivalent_("None", None, "")
            none_item.setRepresentedObject_(NONE_ITEM)
        add = menu.addItemWithTitle_action_keyEquivalent_(f"Add {self._kind_label()} model…", None, "")
        add.setRepresentedObject_(ADD_ITEM)
        if self._reveal_models is not None:
            manage = menu.addItemWithTitle_action_keyEquivalent_("Manage in Models…", None, "")
            manage.setRepresentedObject_(MANAGE_ITEM)
        # By represented object: the recommended header shifts indexes.
        if current:
            popup.selectItemAtIndex_(popup.indexOfItemWithRepresentedObject_(current))
        elif self._allow_none:
            popup.selectItemAtIndex_(popup.indexOfItemWithRepresentedObject_(NONE_ITEM))

        downloading = current is not None and current == active
        downloaded = status.downloaded(current)
        self.progress.setHidden_(not downloading)
        self.cancel.setHidden_(not downloading)
        self.download.setHidden_(downloading or downloaded or current is None)
        self.download.setEnabled_(active is None and scan is not None)
        if current is None:
            state = self._none_text
        elif scan is None:
            state = ""
        elif downloading:
            done, total = status.downloader.progress
            self.progress.setDoubleValue_(done / total if total else 0)
            state = f"{format_gb(done)} of {format_gb(total)}" if total else "Starting…"
        elif status.in_legacy_folder(current):
            state = "✓ Downloaded (old folder)"
        elif downloaded:
            state = f"✓ Downloaded, {size_text(status.size_on_disk(current))}"
        elif current in status.remote:
            state = f"Not downloaded, {size_text(status.remote[current])}"
        else:
            state = "Not downloaded"
        self.state.setStringValue_(state)
        self.reset.setEnabled_(self._has_override())
        if self._switch is not None:
            on = self._switch[0]()
            self.checkbox.setState_(AppKit.NSControlStateValueOn if on else AppKit.NSControlStateValueOff)
            self._dim(on)
        if status.downloader.error and self._error_repo == current:
            set_warning(self.warning, self.warning_text, f"Download failed: {status.downloader.error}")

    # --- actions ----------------------------------------------------------------

    def _reset(self) -> None:
        set_warning(self.warning, self.warning_text, None)
        self._on_reset()
        self.refresh()

    def _picked(self) -> None:
        set_warning(self.warning, self.warning_text, None)
        choice = self.popup.selectedItem().representedObject()
        if choice == ADD_ITEM:
            self.refresh()  # put the selection back until the id checks out
            self._ask_repo()
        elif choice == MANAGE_ITEM:
            self.refresh()
            self._reveal_models()
        elif choice == NONE_ITEM:
            if self._current() is not None:
                self._on_pick(None)
        elif choice != self._current():
            if choice in self._recommended_repos():
                model_library.remember_pick(choice)
                self.status.rescan()
            self._on_pick(choice)
        self.refresh()

    def _kind_label(self) -> str:
        return "Whisper" if self._whisper else model_library.KIND_LABELS[self._kind]

    def _ask_repo(self) -> None:
        role = {model_library.SPEECH: "stt", model_library.TEXT: "chat", model_library.VOICE: "tts"}[self._kind]
        example = models.default_model(role)
        repo = cocoa_ui.text_entry_alert(
            f"Add {self._kind_label()} model",
            f"A Hugging Face repo id, such as {example}.",
            placeholder="owner/name",
            ok_title="Add",
            width=320,
        )
        if not repo or not repo.strip():
            return
        repo = repo.strip()
        self.state.setStringValue_(f"Checking {repo}…")
        threading.Thread(target=self._check_repo, args=(repo,), name="models-check", daemon=True).start()

    def _check_repo(self, repo: str) -> None:
        """Worker: the Hub lookup only; the state is written on the main thread."""
        try:
            found, error = model_library.inspect_remote(repo), None
        except model_library.CheckError as e:
            found, error = None, str(e)
        callAfter(self._repo_checked, repo, found, error)

    def _repo_checked(self, repo: str, found, error: str | None) -> None:
        entry = None
        if error is None:
            entry, error = model_library.accept(repo, *found, want_kind=self._kind, whisper=self._whisper)
        if entry is None:
            set_warning(self.warning, self.warning_text, error)
            self.refresh()
            return
        self._on_pick(repo)
        self.status.rescan()
        self.refresh()
        # The "not an MLX conversion" warning stays until the next change.
        set_warning(self.warning, self.warning_text, error)

    def _download(self) -> None:
        repo = self._current()
        downloader = self.status.downloader
        if repo is None or downloader.active_repo is not None:
            return
        set_warning(self.warning, self.warning_text, None)
        self._error_repo = repo
        downloader.start(repo)
