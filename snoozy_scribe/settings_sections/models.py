"""Settings › Models: the model server, which model serves each role, and the
Hugging Face cache those models live in.

Choices go to the `server` dict in data/dictation-state.json, always merged
whole. Cache scans, Hub lookups, remote sizes and deletes run on daemon
threads and come back through callAfter; only the main thread touches the
views or writes the state file. Main thread only, except where noted.
"""

from __future__ import annotations

import logging
import threading

import AppKit
import Foundation
from PyObjCTools.AppHelper import callAfter

from snoozy_scribe import cocoa_ui
from snoozy_scribe.dictation.state import update_state
from snoozy_scribe.server import models
from snoozy_scribe.server.controller import ServerController
from snoozy_scribe.server.download import Downloader

log = logging.getLogger(__name__)

ROLE_LABELS = {"chat": "Chat", "stt": "Speech to text", "tts": "Text to speech"}
NONE_ITEM = "__none__"
OTHER_ITEM = "__other__"
POPUP_WIDTH = 280


def _size(n: int | None) -> str:
    if n is None:
        return "size unknown"
    if n < 1024**3:
        return f"{n / 1024**2:.0f} MB"
    return f"{n / 1024**3:.1f} GB"


def _short(repo: str) -> str:
    return repo.split("/", 1)[-1]


def _fill(view, container) -> None:
    view.setTranslatesAutoresizingMaskIntoConstraints_(False)
    view.leadingAnchor().constraintEqualToAnchor_(container.leadingAnchor()).setActive_(True)
    view.trailingAnchor().constraintEqualToAnchor_(container.trailingAnchor()).setActive_(True)


def _warning_line():
    """An inline warning: triangle symbol plus orange secondary-size text, hidden until set."""
    icon = AppKit.NSImageView.imageViewWithImage_(cocoa_ui.symbol("exclamationmark.triangle.fill", 11, "Warning"))
    icon.setContentTintColor_(AppKit.NSColor.systemOrangeColor())
    text = cocoa_ui.label("", size=11)
    text.setTextColor_(AppKit.NSColor.systemOrangeColor())
    text.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
    line = cocoa_ui.stack([icon, text], vertical=False, spacing=4)
    line.setHidden_(True)
    return line, text


def _set_warning(line, text, message: str | None) -> None:
    text.setStringValue_(message or "")
    line.setHidden_(not message)


class _RoleRow:
    """One role: popup, download state, Download/Cancel and Reset."""

    def __init__(self, section: ModelsSection, role: str) -> None:
        targets = section._targets
        self.role = role
        self.popup = AppKit.NSPopUpButton.alloc().initWithFrame_pullsDown_(AppKit.NSMakeRect(0, 0, POPUP_WIDTH, 26), False)
        self.popup.setTranslatesAutoresizingMaskIntoConstraints_(False)
        self.popup.widthAnchor().constraintEqualToConstant_(POPUP_WIDTH).setActive_(True)
        target = cocoa_ui.ActionTarget(lambda _s: section._picked(role))
        targets.append(target)
        self.popup.setTarget_(target)
        self.popup.setAction_("perform:")

        self.state = cocoa_ui.label("", size=12, secondary=True)
        self.state.setFont_(AppKit.NSFont.monospacedDigitSystemFontOfSize_weight_(12, AppKit.NSFontWeightRegular))
        self.download = cocoa_ui.button("Download", lambda _s: section._download(role), targets)
        self.download.setImage_(cocoa_ui.symbol("arrow.down.circle", 13))
        self.download.setImagePosition_(AppKit.NSImageLeading)
        self.progress = AppKit.NSProgressIndicator.alloc().init()
        self.progress.setStyle_(AppKit.NSProgressIndicatorStyleBar)
        self.progress.setIndeterminate_(False)
        self.progress.setMinValue_(0)
        self.progress.setMaxValue_(1)
        self.progress.setTranslatesAutoresizingMaskIntoConstraints_(False)
        self.progress.widthAnchor().constraintEqualToConstant_(140).setActive_(True)
        self.cancel = cocoa_ui.button("Cancel", lambda _s: section._downloader.cancel(), targets)
        self.reset = cocoa_ui.button("Reset to default", lambda _s: section._reset(role), targets)
        self.warning, self.warning_text = _warning_line()

        top = cocoa_ui.row(ROLE_LABELS[role], self.popup)
        bottom = cocoa_ui.row(self.state, self.progress, self.cancel, self.download, self.reset)
        self.view = cocoa_ui.stack([top, bottom, self.warning], spacing=6)
        _fill(top, self.view)
        _fill(bottom, self.view)


class ModelsSection:
    title = "Models"
    symbol = "cpu"

    def __init__(self, server: ServerController, downloader: Downloader) -> None:
        self._server = server
        self._downloader = downloader
        self._targets: list = []
        self._rows: dict[str, _RoleRow] = {}
        # From the last cache scan (None until the first one lands).
        self._scan: dict | None = None
        self._scan_serial = 0
        self._remote: dict[str, int | None] = {}  # remote sizes fetched this session
        self._fetching: set[str] = set()
        self._shown = False
        self._last_active: str | None = None

    # --- build ---------------------------------------------------------------

    def build(self):
        t = self._targets
        self._switch = AppKit.NSSwitch.alloc().init()
        switch_target = cocoa_ui.ActionTarget(lambda _s: self._server.set_enabled(bool(self._switch.state())))
        t.append(switch_target)
        self._switch.setTarget_(switch_target)
        self._switch.setAction_("perform:")
        self._status = cocoa_ui.label("", secondary=True)
        self._unload = cocoa_ui.button("Unload models", lambda _s: self._server.unload(), t)
        server_group = cocoa_ui.group(
            [cocoa_ui.row("Model server", self._status, self._unload, self._switch)],
            heading="Model server",
            help="Serves the models below to other apps on this Mac. They load on the first request.",
        )

        for role in models.ROLES:
            self._rows[role] = _RoleRow(self, role)
        roles_group = cocoa_ui.group([row.view for row in self._rows.values()], heading="Roles")

        self._memory = cocoa_ui.label("", secondary=True)
        self._memory.setFont_(AppKit.NSFont.monospacedDigitSystemFontOfSize_weight_(13, AppKit.NSFontWeightRegular))
        self._allow = cocoa_ui.checkbox("Allow loading anyway", lambda _s: self._allow_changed(), t)
        memory_group = cocoa_ui.group(
            [cocoa_ui.row(self._memory), cocoa_ui.row(self._allow)],
            heading="Memory",
            help=f"The server refuses to load models over {models.MEMORY_LIMIT:.0%} of RAM unless allowed.",
        )

        self._folder = cocoa_ui.label("", secondary=True)
        self._folder.setLineBreakMode_(AppKit.NSLineBreakByTruncatingMiddle)
        self._folder.setSelectable_(True)
        show = cocoa_ui.button("Show in Finder", lambda _s: self._show_folder(), t)
        show.setImage_(cocoa_ui.symbol("folder", 13))
        show.setImagePosition_(AppKit.NSImageLeading)
        folder_group = cocoa_ui.group(
            [cocoa_ui.row(self._folder, show)],
            heading="Model folder",
            help="Set by server.model_cache_dir in config.yaml.",
        )
        self._folder_help = folder_group.arrangedSubviews()[-1]

        self._cache_group = self._cache_view()
        self._column = cocoa_ui.stack(
            [server_group, roles_group, memory_group, folder_group, self._cache_group], spacing=20, fill=True
        )
        self._refresh_server()
        self._refresh_roles()
        return self._column

    def _cache_view(self):
        """The "Downloaded models" group from the last scan."""
        rows = []
        scan = self._scan
        if scan is None:
            rows.append(cocoa_ui.row(cocoa_ui.label("Reading the cache…", secondary=True)))
        elif not scan["cached"]:
            rows.append(cocoa_ui.row(cocoa_ui.label("No models in the cache.", secondary=True)))
        else:
            active = self._downloader.active_repo
            for repo, size, role in scan["cached"]:
                name = cocoa_ui.label(repo)
                name.setLineBreakMode_(AppKit.NSLineBreakByTruncatingMiddle)
                detail = cocoa_ui.label(f"{_size(size)} · {ROLE_LABELS.get(role, 'no role')}", size=12, secondary=True)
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
                rows.append(cocoa_ui.row(name, detail, trash))
        return cocoa_ui.group(rows, heading="Downloaded models", help="Every model in the shared Hugging Face cache.")

    def _replace_cache_view(self) -> None:
        old = self._cache_group
        self._cache_group = self._cache_view()
        self._column.addArrangedSubview_(self._cache_group)
        _fill(self._cache_group, self._column)
        self._column.removeArrangedSubview_(old)
        old.removeFromSuperview()

    # --- shown / hidden ------------------------------------------------------

    def did_show(self) -> None:
        self._shown = True
        self._server.add_listener(self._refresh_server)
        self._downloader.add_listener(self._download_changed)
        self._refresh_server()
        self._rescan()

    def did_hide(self) -> None:
        self._shown = False
        self._last_active: str | None = None
        self._server.remove_listener(self._refresh_server)
        self._downloader.remove_listener(self._download_changed)

    # --- scanning (worker thread, results on the main thread) -----------------

    def _rescan(self) -> None:
        self._scan_serial += 1
        serial = self._scan_serial
        threading.Thread(target=self._scan_worker, args=(serial,), name="models-scan", daemon=True).start()

    def _scan_worker(self, serial: int) -> None:
        try:
            cached = models.cached_repos()
            entries = [(repo.repo_id, repo.size_on_disk, models.guess_role(repo.repo_id)) for repo in cached]
            ids = [repo_id for repo_id, _size_, _role in entries]
            choices = {role: models.role_choices(role, ids) for role in models.ROLES}
            assigned = {role: models.assigned(role) for role in models.ROLES}
            listed = {r for repos in choices.values() for r in repos} | {r for r in assigned.values() if r}
            scan = {
                "cached": entries,
                "sizes": {repo_id: size for repo_id, size, _role in entries},
                "downloaded": {r for r in listed if models.is_downloaded(r)},
                "choices": choices,
                "ram": models.ram_bytes(),
                "cache_dir": models.cache_dir(),
            }
        except Exception:
            log.exception("models: cache scan failed")
            return
        callAfter(self._scanned, serial, scan)

    def _scanned(self, serial: int, scan: dict) -> None:
        if serial != self._scan_serial:
            return
        self._scan = scan
        self._replace_cache_view()
        self._refresh_roles()
        # Remote sizes for every listed repo that isn't downloaded.
        wanted = [
            repo
            for repos in scan["choices"].values()
            for repo in [*repos, *(r for r in (models.assigned(role) for role in models.ROLES) if r)]
            if repo not in scan["downloaded"] and repo not in self._remote and repo not in self._fetching
        ]
        for repo in dict.fromkeys(wanted):
            self._fetching.add(repo)
            threading.Thread(target=self._fetch_size, args=(repo,), name="models-size", daemon=True).start()

    def _fetch_size(self, repo: str) -> None:
        size = models.remote_size(repo)
        callAfter(self._size_fetched, repo, size)

    def _size_fetched(self, repo: str, size: int | None) -> None:
        self._fetching.discard(repo)
        self._remote[repo] = size
        self._refresh_roles()

    # --- refreshing ----------------------------------------------------------

    def _refresh_server(self) -> None:
        self._switch.setState_(AppKit.NSControlStateValueOn if self._server.running else AppKit.NSControlStateValueOff)
        self._status.setStringValue_(self._server.status_label())
        self._unload.setHidden_(self._server.engine_state != "running")

    def _entry_title(self, repo: str, default: str) -> str:
        title = _short(repo) + (" (default)" if repo == default else "")
        scan = self._scan
        if scan is None:
            return title
        if repo in scan["downloaded"]:
            return f"{title}  ✓"
        if repo in self._remote:
            return f"{title}  {_size(self._remote[repo])}"
        return title

    def _refresh_roles(self) -> None:
        scan = self._scan
        active = self._downloader.active_repo
        for role, row in self._rows.items():
            current = models.assigned(role)
            default = models.default_model(role)
            choices = list(scan["choices"][role]) if scan else [default]
            if current and current not in choices:
                choices.append(current)  # set in config.yaml
            popup = row.popup
            popup.removeAllItems()
            menu = popup.menu()
            for repo in choices:
                item = menu.addItemWithTitle_action_keyEquivalent_(self._entry_title(repo, default), None, "")
                item.setRepresentedObject_(repo)
                item.setToolTip_(repo)
            menu.addItem_(AppKit.NSMenuItem.separatorItem())
            none_item = menu.addItemWithTitle_action_keyEquivalent_("None", None, "")
            none_item.setRepresentedObject_(NONE_ITEM)
            other = menu.addItemWithTitle_action_keyEquivalent_("Other repo id…", None, "")
            other.setRepresentedObject_(OTHER_ITEM)
            popup.selectItemAtIndex_(choices.index(current) if current else len(choices) + 1)

            downloading = current is not None and current == active
            downloaded = scan is not None and current in scan["downloaded"]
            row.progress.setHidden_(not downloading)
            row.cancel.setHidden_(not downloading)
            row.download.setHidden_(downloading or downloaded or current is None)
            row.download.setEnabled_(active is None and scan is not None)
            if current is None:
                state = "No model: requests for this role are refused."
            elif scan is None:
                state = ""
            elif downloading:
                done, total = self._downloader.progress
                row.progress.setDoubleValue_(done / total if total else 0)
                state = f"{done / 1024**3:.1f} of {total / 1024**3:.1f} GB" if total else "Starting…"
            elif downloaded:
                state = f"✓ Downloaded, {_size(scan['sizes'].get(current))}"
            elif current in self._remote:
                state = f"Not downloaded, {_size(self._remote[current])}"
            else:
                state = "Not downloaded"
            row.state.setStringValue_(state)
            row.reset.setEnabled_(self._has_override(role))
            if self._downloader.error and self._downloader_repo_for_error == current:
                _set_warning(row.warning, row.warning_text, f"Download failed: {self._downloader.error}")
        self._refresh_memory()

    _downloader_repo_for_error: str | None = None

    def _has_override(self, role: str) -> bool:
        saved = models.server_state().get("models")
        return isinstance(saved, dict) and role in saved

    def _refresh_memory(self) -> None:
        scan = self._scan
        if scan is None:
            self._memory.setStringValue_("Assigned models: measuring…")
            return
        total, missing, unknown = 0, False, False
        for repo in dict.fromkeys(r for r in (models.assigned(role) for role in models.ROLES) if r):
            if repo in scan["downloaded"]:
                total += scan["sizes"].get(repo, 0)
            elif self._remote.get(repo) is not None:
                total += self._remote[repo]
                missing = True
            else:
                unknown = True
        ram = scan["ram"]
        limit = ram * models.MEMORY_LIMIT
        text = f"Assigned models: {total / 1024**3:.1f} GB of {ram / 1024**3:.0f} GB RAM (limit {limit / 1024**3:.0f} GB)"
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
        directory, source = scan["cache_dir"]
        self._folder.setStringValue_(str(directory).replace(str(Foundation.NSHomeDirectory()), "~", 1))
        self._folder_help.setStringValue_(
            f"From {source}. Change it with server.model_cache_dir in config.yaml."
            if source != "server.model_cache_dir"
            else "From server.model_cache_dir in config.yaml."
        )

    # --- actions -------------------------------------------------------------

    def _save(self, change) -> None:
        """Apply `change(server_dict)` to the saved `server` dict, merged whole."""
        saved = models.server_state()
        change(saved)
        update_state(server=saved)

    def _reassigned(self) -> None:
        # mlx_vlm keeps every loaded model resident: drop the old set.
        if self._server.engine_state != "stopped":
            self._server.unload()
        self._refresh_roles()

    def _assign(self, role: str, repo: str | None) -> None:
        def change(saved):
            assigned = saved.get("models") if isinstance(saved.get("models"), dict) else {}
            assigned[role] = repo
            saved["models"] = assigned

        self._save(change)
        self._reassigned()

    def _reset(self, role: str) -> None:
        def change(saved):
            assigned = saved.get("models")
            if isinstance(assigned, dict):
                assigned.pop(role, None)
                if not assigned:
                    saved.pop("models")

        self._save(change)
        _set_warning(self._rows[role].warning, self._rows[role].warning_text, None)
        self._reassigned()

    def _picked(self, role: str) -> None:
        row = self._rows[role]
        _set_warning(row.warning, row.warning_text, None)
        choice = row.popup.selectedItem().representedObject()
        if choice == OTHER_ITEM:
            self._refresh_roles()  # put the selection back until the id checks out
            self._ask_repo(role)
        elif choice == NONE_ITEM:
            if models.assigned(role) is not None:
                self._assign(role, None)
        elif choice != models.assigned(role):
            self._assign(role, choice)

    def _ask_repo(self, role: str) -> None:
        alert = AppKit.NSAlert.alloc().init()
        alert.setMessageText_(f"Other model for {ROLE_LABELS[role]}")
        alert.setInformativeText_("A Hugging Face repo id, such as mlx-community/whisper-large-v3-turbo-asr-fp16.")
        field = cocoa_ui.text_field("owner/name")
        field.setFrame_(AppKit.NSMakeRect(0, 0, 320, 24))
        alert.setAccessoryView_(field)
        alert.addButtonWithTitle_("Add")
        alert.addButtonWithTitle_("Cancel")
        alert.window().setInitialFirstResponder_(field)
        if alert.runModal() != AppKit.NSAlertFirstButtonReturn:
            return
        repo = field.stringValue().strip()
        if not repo:
            return
        row = self._rows[role]
        row.state.setStringValue_(f"Checking {repo}…")
        threading.Thread(target=self._check_repo, args=(role, repo), name="models-check", daemon=True).start()

    def _check_repo(self, role: str, repo: str) -> None:
        from huggingface_hub import HfApi
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

        error = None
        try:
            HfApi().model_info(repo)
        except GatedRepoError:
            error = f"{repo} is gated; accept its terms on huggingface.co and log in with hf auth login."
        except RepositoryNotFoundError:
            error = f"Not found: {repo}"
        except Exception as e:
            log.info("models: couldn't check %s: %s", repo, e)
            error = "Couldn't reach Hugging Face; check the connection."
        callAfter(self._repo_checked, role, repo, error)

    def _repo_checked(self, role: str, repo: str, error: str | None) -> None:
        row = self._rows[role]
        if error:
            _set_warning(row.warning, row.warning_text, error)
            self._refresh_roles()
            return

        def change(saved):
            added = saved.get("added") if isinstance(saved.get("added"), dict) else {}
            repos = [r for r in added.get(role, []) if r != repo]
            added[role] = [*repos, repo]
            saved["added"] = added
            assigned = saved.get("models") if isinstance(saved.get("models"), dict) else {}
            assigned[role] = repo
            saved["models"] = assigned

        self._save(change)
        self._reassigned()
        self._rescan()

    def _download(self, role: str) -> None:
        repo = models.assigned(role)
        if repo is None or self._downloader.active_repo is not None:
            return
        _set_warning(self._rows[role].warning, self._rows[role].warning_text, None)
        self._downloader_repo_for_error = repo
        self._downloader.start(repo)

    def _download_changed(self) -> None:
        active = self._downloader.active_repo
        if active != self._last_active:
            self._last_active = active
            if active is None:
                self._rescan()  # finished, failed or cancelled
            else:
                self._replace_cache_view()  # its Delete is disabled while downloading
        self._refresh_roles()

    def _delete(self, repo: str) -> None:
        if repo == self._downloader.active_repo:
            return
        if not cocoa_ui.ask_yes_no(
            f"Delete {_short(repo)}?",
            f"This removes {repo} from the shared Hugging Face cache. Other apps that use it will need to download it again.",
        ):
            return
        assigned_roles = [role for role in models.ROLES if models.assigned(role) == repo]
        stop = bool(assigned_roles) and self._server.engine_state != "stopped"

        def work() -> None:
            if stop:
                self._server.stop_engine()
            try:
                models.delete_repo(repo)
                error = None
            except Exception as e:
                log.exception("models: couldn't delete %s", repo)
                error = str(e)
            callAfter(self._deleted, repo, assigned_roles, error)

        threading.Thread(target=work, name="models-delete", daemon=True).start()

    def _deleted(self, repo: str, assigned_roles: list[str], error: str | None) -> None:
        if error:
            AppKit.NSApp.activateIgnoringOtherApps_(True)
            alert = AppKit.NSAlert.alloc().init()
            alert.setMessageText_(f"Couldn't delete {_short(repo)}")
            alert.setInformativeText_(error)
            alert.runModal()

        def change(saved):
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

        self._save(change)
        self._remote.pop(repo, None)
        self._rescan()

    def _allow_changed(self) -> None:
        allowed = self._allow.state() == AppKit.NSControlStateValueOn

        def change(saved):
            saved["allow_over_memory"] = allowed

        self._save(change)
        self._refresh_memory()

    def _show_folder(self) -> None:
        directory = models.cache_dir()[0]
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            log.warning("models: couldn't create %s: %s", directory, e)
            return
        url = Foundation.NSURL.fileURLWithPath_(str(directory))
        AppKit.NSWorkspace.sharedWorkspace().activateFileViewerSelectingURLs_([url])
