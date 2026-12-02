"""Settings › Model Server: who can reach the server, which model serves
each role, and whether they fit in memory.

Access is one choice of three (Off / This Mac only / This Mac and local
network): a network bind includes this Mac, so "network but not this Mac"
isn't a real state. It maps onto `server.enabled` (and, with #112,
`server.lan_access`).

Choices go to the `server` dict in data/dictation-state.json, always merged
whole. Cache scans, Hub lookups, remote sizes and deletes run on daemon
threads and come back through callAfter; only the main thread touches the
views or writes the state file. Main thread only, except where noted.
"""

from __future__ import annotations

import logging

import AppKit

from snoozy_scribe import cocoa_ui
from snoozy_scribe.dictation.state import update_state
from snoozy_scribe.server import models
from snoozy_scribe.server.controller import ServerController
from snoozy_scribe.settings_sections.model_picker import (
    ModelPickerRow,
    ModelStatus,
)

log = logging.getLogger(__name__)

ROLE_LABELS = {"chat": "Chat", "stt": "Speech to text", "tts": "Text to speech"}


ACCESS_OFF = "off"
ACCESS_LOCAL = "local"
ACCESS_LAN = "lan"
ACCESS_ITEMS = [(ACCESS_OFF, "Off"), (ACCESS_LOCAL, "This Mac only"), (ACCESS_LAN, "This Mac and local network")]


class ModelServerSection:
    title = "Model Server"
    symbol = "server.rack"

    def __init__(self, server: ServerController, status: ModelStatus) -> None:
        self._server = server
        self._status = status
        self._downloader = status.downloader
        self._targets: list = []
        self._rows: dict[str, ModelPickerRow] = {}
        self._shown = False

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
        self._access = AppKit.NSPopUpButton.alloc().initWithFrame_pullsDown_(AppKit.NSMakeRect(0, 0, 240, 26), False)
        self._access.setAutoenablesItems_(False)
        for value, title in ACCESS_ITEMS:
            self._access.addItemWithTitle_(title)
            item = self._access.lastItem()
            item.setRepresentedObject_(value)
            if value == ACCESS_LAN:
                item.setEnabled_(False)
                item.setToolTip_("Coming with LAN access")
        access_target = cocoa_ui.ActionTarget(lambda _s: self._access_picked())
        t.append(access_target)
        self._access.setTarget_(access_target)
        self._access.setAction_("perform:")
        self._status_label = cocoa_ui.label("", secondary=True)
        self._unload = cocoa_ui.button("Unload Models", lambda _s: self._server.unload(), t)
        server_group = cocoa_ui.group(
            [cocoa_ui.row("Access", self._access), cocoa_ui.row(self._status_label, self._unload)],
            heading="Model server",
            help="Serves the models below to other apps. They load on the first request.",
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

        self._column = cocoa_ui.stack(
            [server_group, roles_group, memory_group], spacing=20, fill=True
        )
        self._refresh_server()
        self._refresh_roles()
        return self._column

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
        self._refresh_roles()

    # --- refreshing ----------------------------------------------------------

    def _access_value(self) -> str:
        return ACCESS_LOCAL if models.enabled() else ACCESS_OFF

    def _access_picked(self) -> None:
        value = self._access.selectedItem().representedObject()
        if value == self._access_value():
            return
        if value == ACCESS_OFF:
            self._server.set_enabled(False)
        elif value == ACCESS_LOCAL:
            self._server.set_enabled(True)
        self._refresh_server()

    def _refresh_server(self) -> None:
        self._access.selectItemAtIndex_(self._access.indexOfItemWithRepresentedObject_(self._access_value()))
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

    def _allow_changed(self) -> None:
        allowed = self._allow.state() == AppKit.NSControlStateValueOn

        def change(saved):
            saved["allow_over_memory"] = allowed

        self._save(change)
        self._refresh_memory()
