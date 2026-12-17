"""Settings › General: launch at login and keeping the Mac awake, the
settings folder, updates and repair, then Permissions
(settings_sections/permissions.py) as the last group. Main thread only.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import AppKit
import Foundation
from PyObjCTools.AppHelper import callAfter

from snoozy_scribe import cocoa_ui, paths, settings_store
from snoozy_scribe.config import setting
from snoozy_scribe.login_item import login_item_enabled, set_login_item
from snoozy_scribe.settings_sections.controls import set_on, switch
from snoozy_scribe.settings_sections.model_picker import fill, set_warning, warning_line
from snoozy_scribe.settings_sections.permissions import PermissionsSection

log = logging.getLogger(__name__)


def tilde(path) -> str:
    return str(path).replace(str(Foundation.NSHomeDirectory()), "~", 1)


def show_in_finder(directory) -> None:
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        log.warning("settings: couldn't create %s: %s", directory, e)
        return
    url = Foundation.NSURL.fileURLWithPath_(str(directory))
    AppKit.NSWorkspace.sharedWorkspace().activateFileViewerSelectingURLs_([url])


class GeneralSection:
    title = "General"
    symbol = "gearshape"

    def __init__(
        self,
        *,
        on_check_updates: Callable[[], None] | None = None,
        on_repair: Callable[[], None] | None = None,
        permissions: PermissionsSection | None = None,
    ) -> None:
        self._permissions = permissions
        self._permissions_view = None
        self._on_check_updates = on_check_updates
        self._on_repair = on_repair
        self._targets: list = []

    # --- build ---------------------------------------------------------------

    def build(self):
        t = self._targets
        self._login = AppKit.NSSwitch.alloc().init()
        login_target = cocoa_ui.ActionTarget(lambda _s: self._login_changed())
        t.append(login_target)
        self._login.setTarget_(login_target)
        self._login.setAction_("perform:")
        self._login_warning, self._login_warning_text = warning_line()
        # The warning sits under the switch in the same group row, so a hidden
        # warning leaves no empty row behind.
        login_row = cocoa_ui.row("Launch at login", self._login)
        login_cell = cocoa_ui.stack([login_row, self._login_warning], spacing=6)
        fill(login_row, login_cell)
        self._keep_awake = switch(lambda on: settings_store.set_override("keep_awake", on), t)
        startup = cocoa_ui.group(
            [login_cell, cocoa_ui.row("Keep Mac awake while working", self._keep_awake)],
            heading="Startup",
            help="Transcriptions and model-server requests hold off idle sleep. The display can still sleep, "
            "and closing the lid or choosing Sleep still sleeps the Mac.",
        )

        settings_label = cocoa_ui.label(tilde(paths.SETTINGS_DIR), secondary=True)
        settings_label.setLineBreakMode_(AppKit.NSLineBreakByTruncatingMiddle)
        settings_label.setSelectable_(True)
        show_settings = cocoa_ui.button("Show in Finder", lambda _s: show_in_finder(paths.SETTINGS_DIR), t)
        show_settings.setImage_(cocoa_ui.symbol("folder", 13))
        show_settings.setImagePosition_(AppKit.NSImageLeading)
        files = cocoa_ui.group(
            [cocoa_ui.row(settings_label, show_settings)],
            heading="Settings folder",
            help="config.yaml, vocabularies and prompt overrides.",
        )

        groups = [startup, files]
        if self._on_check_updates is not None:
            groups.append(
                cocoa_ui.group(
                    [cocoa_ui.row("Check for a newer version", cocoa_ui.button("Check Now", lambda _s: self._on_check_updates(), t))],
                    heading="Updates",
                )
            )
        if self._on_repair is not None:
            groups.append(
                cocoa_ui.group(
                    [cocoa_ui.row("Reinstall the app's libraries", cocoa_ui.button("Repair Installation…", lambda _s: self._on_repair(), t))],
                    heading="Maintenance",
                    help="Settings, vocabularies and models are kept.",
                )
            )
        if self._permissions is not None:
            self._permissions_view = self._permissions.build()
            groups.append(self._permissions_view)
        self._column = cocoa_ui.stack(groups, spacing=20, fill=True)
        self._refresh()
        return self._column

    # --- shown / hidden ------------------------------------------------------

    def did_show(self) -> None:
        self._refresh()
        if self._permissions is not None:
            self._permissions.did_show()

    def did_hide(self) -> None:
        if self._permissions is not None:
            self._permissions.did_hide()

    def reveal(self, anchor: str) -> None:
        """Scroll the group named `anchor` ("Permissions") into view."""
        if anchor == "Permissions" and self._permissions_view is not None:
            # After the window's first layout, so the scroll view has its size.
            callAfter(self._scroll_to, self._permissions_view)

    @staticmethod
    def _scroll_to(view) -> None:
        window = view.window()
        if window is not None:
            window.layoutIfNeeded()
        view.scrollRectToVisible_(view.bounds())

    # --- refreshing ----------------------------------------------------------

    def _refresh(self) -> None:
        on = login_item_enabled()
        self._login.setState_(AppKit.NSControlStateValueOn if on else AppKit.NSControlStateValueOff)
        set_on(self._keep_awake, bool(setting(settings_store.effective_config_or_empty(), "keep_awake")))

    # --- actions -------------------------------------------------------------

    def _login_changed(self) -> None:
        error = set_login_item(self._login.state() == AppKit.NSControlStateValueOn)
        set_warning(self._login_warning, self._login_warning_text, error)
        self._refresh()
