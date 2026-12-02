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
from snoozy_scribe.settings_sections.model_picker import (
    ModelPickerRow,
    ModelStatus,
    fill,
    short,
    size_text,
)

log = logging.getLogger(__name__)

ROLE_LABELS = {"chat": "Chat", "stt": "Speech to text", "tts": "Text to speech"}


class ModelsSection:
    title = "Models"
    symbol = "cpu"

    def __init__(self, server: ServerController, status: ModelStatus) -> None:
        self._server = server
        self._status = status
        self._downloader = status.downloader
        self._targets: list = []
        self._rows: dict[str, ModelPickerRow] = {}
        self._shown = False
        self._last_active: str | None = None

    # --- build ---------------------------------------------------------------

    def _role_row(self, role: str) -> ModelPickerRow:
        def pick(repo):
            self._assign(role, repo)

        def other(repo):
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

        return ModelPickerRow(
            ROLE_LABELS[role],
            self._status,
            self._targets,
            choices=lambda: models.role_choices(role, self._status.cached_ids()),
            current=lambda: models.assigned(role),
            default=lambda: models.default_model(role),
            has_override=lambda: self._has_override(role),
            on_pick=pick,
            on_reset=lambda: self._reset(role),
            on_other=other,
            allow_none=True,
        )

    def build(self):
        t = self._targets
        self._switch = AppKit.NSSwitch.alloc().init()
        switch_target = cocoa_ui.ActionTarget(lambda _s: self._server.set_enabled(bool(self._switch.state())))
        t.append(switch_target)
        self._switch.setTarget_(switch_target)
        self._switch.setAction_("perform:")
        self._status_label = cocoa_ui.label("", secondary=True)
        self._unload = cocoa_ui.button("Unload models", lambda _s: self._server.unload(), t)
        server_group = cocoa_ui.group(
            [cocoa_ui.row("Model server", self._status_label, self._unload, self._switch)],
            heading="Model server",
            help="Serves the models below to other apps on this Mac. They load on the first request.",
        )

        for role in models.ROLES:
            self._rows[role] = self._role_row(role)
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
            help="Set by model_cache_dir in config.yaml.",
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
        scan = self._status.scan
        if scan is None:
            rows.append(cocoa_ui.row(cocoa_ui.label("Reading the cache…", secondary=True)))
        elif not scan["cached"]:
            rows.append(cocoa_ui.row(cocoa_ui.label("No models in the cache.", secondary=True)))
        else:
            active = self._downloader.active_repo
            for repo, size in scan["cached"]:
                role = models.guess_role(repo)
                name = cocoa_ui.label(repo)
                name.setLineBreakMode_(AppKit.NSLineBreakByTruncatingMiddle)
                detail = cocoa_ui.label(f"{size_text(size)} · {ROLE_LABELS.get(role, 'no role')}", size=12, secondary=True)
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
        fill(self._cache_group, self._column)
        self._column.removeArrangedSubview_(old)
        old.removeFromSuperview()

    # --- shown / hidden ------------------------------------------------------

    def did_show(self) -> None:
        self._shown = True
        self._server.add_listener(self._refresh_server)
        self._status.add_listener(self._status_changed)
        self._refresh_server()
        self._status.rescan()

    def did_hide(self) -> None:
        self._shown = False
        self._server.remove_listener(self._refresh_server)
        self._status.remove_listener(self._status_changed)

    def _status_changed(self) -> None:
        active = self._downloader.active_repo
        if active != self._last_active or self._status.scan is not self._listed_scan:
            self._last_active = active
            self._listed_scan = self._status.scan
            self._replace_cache_view()  # a new scan, or a Delete disabled while its repo downloads
        self._refresh_roles()

    _listed_scan: dict | None = None

    # --- refreshing ----------------------------------------------------------

    def _refresh_server(self) -> None:
        self._switch.setState_(AppKit.NSControlStateValueOn if self._server.running else AppKit.NSControlStateValueOff)
        self._status_label.setStringValue_(self._server.status_label())
        self._unload.setHidden_(self._server.engine_state != "running")

    def _refresh_roles(self) -> None:
        for row in self._rows.values():
            row.refresh()
        self._refresh_memory()

    def _has_override(self, role: str) -> bool:
        saved = models.server_state().get("models")
        return isinstance(saved, dict) and role in saved

    def _refresh_memory(self) -> None:
        status = self._status
        scan = status.scan
        if scan is None:
            self._memory.setStringValue_("Assigned models: measuring…")
            return
        total, missing, unknown = 0, False, False
        for repo in dict.fromkeys(r for r in (models.assigned(role) for role in models.ROLES) if r):
            if status.downloaded(repo):
                total += status.size_on_disk(repo) or 0
            elif status.remote.get(repo) is not None:
                total += status.remote[repo]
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
            f"From {source}. Change it with model_cache_dir in config.yaml."
            if source not in ("model_cache_dir", "server.model_cache_dir")
            else f"From {source} in config.yaml."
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
        self._reassigned()

    def _delete(self, repo: str) -> None:
        if repo == self._downloader.active_repo:
            return
        if not cocoa_ui.ask_yes_no(
            f"Delete {short(repo)}?",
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
            alert.setMessageText_(f"Couldn't delete {short(repo)}")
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
        self._status.forget(repo)
        self._status.rescan()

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
