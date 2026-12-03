"""Settings › General › Permissions: Microphone and Accessibility, with live
status. GeneralSection hosts it as its last group and forwards did_show and
did_hide.

The status and prompt logic is dictation/permissions.py's; this section only
shows it. Status is polled once a second while General is on screen.
Main thread only.
"""

from __future__ import annotations

import logging

import AppKit

from snoozy_scribe import cocoa_ui
from snoozy_scribe.dictation.permissions import PERMISSIONS, open_settings, request, status

log = logging.getLogger(__name__)

ROWS = {
    "microphone": ("Microphone", "to record"),
    "accessibility": ("Accessibility", "for the hotkeys, pasting and window titles"),
}
# Consecutive polls with Accessibility granted but no tap before Relaunch shows.
RELAUNCH_AFTER_POLLS = 2


class PermissionsSection:
    """One row per permission with a live status and a Grant / Open Settings button.

    `tap_active()` reports whether the hotkey tap exists. Relaunch is offered
    (only when `can_relaunch`) once Accessibility is granted but the tap
    still hasn't come up, which is the "needs a restart" case.
    """

    def __init__(self, tap_active, can_relaunch: bool) -> None:
        self._tap_active = tap_active
        self._can_relaunch = can_relaunch
        self._requested: set[str] = set()
        self._inactive_polls = 0
        # AppKit holds targets weakly; this keeps them alive.
        self._targets: list = []
        self._timer = cocoa_ui.Repeater(1, self.refresh)
        self._marks: dict[str, AppKit.NSImageView] = {}
        self._words: dict[str, AppKit.NSTextField] = {}
        self._buttons: dict[str, AppKit.NSButton] = {}
        self._view = None

    def build(self):
        rows = []
        for name in PERMISSIONS:
            title, purpose = ROWS[name]
            leading = cocoa_ui.stack([cocoa_ui.label(title), cocoa_ui.label(purpose, size=11, secondary=True)], spacing=2)
            mark = AppKit.NSImageView.alloc().init()
            word = cocoa_ui.label("", secondary=True)
            button = cocoa_ui.button("Grant", lambda _s, n=name: self._row_clicked(n), self._targets)
            self._marks[name] = mark
            self._words[name] = word
            self._buttons[name] = button
            rows.append(cocoa_ui.row(leading, mark, word, button))
        group = cocoa_ui.group(rows, heading="Permissions")

        self._status = cocoa_ui.label("", secondary=True)
        self._relaunch = cocoa_ui.button("Relaunch", lambda _s: self._relaunch_app(), self._targets)
        footer = cocoa_ui.row(self._status, self._relaunch)

        column = cocoa_ui.stack([group, footer], spacing=16, fill=True)
        # No refresh here: did_show() follows at once, and a second poll
        # would count toward RELAUNCH_AFTER_POLLS.
        self._view = column
        return column

    def did_show(self) -> None:
        self.refresh()
        if not self._timer.is_running():
            self._timer.start()

    def did_hide(self) -> None:
        self._timer.stop()

    def refresh(self) -> None:
        states = {name: status(name) for name in PERMISSIONS}
        for name, state in states.items():
            granted = state == "granted"
            mark = self._marks[name]
            mark.setImage_(cocoa_ui.symbol("checkmark.circle.fill" if granted else "xmark.circle.fill", 15))
            mark.setContentTintColor_(AppKit.NSColor.systemGreenColor() if granted else AppKit.NSColor.systemRedColor())
            self._words[name].setStringValue_("granted" if granted else "not granted")
            button = self._buttons[name]
            button.setHidden_(granted)
            button.setTitle_("Grant" if self._grant_next(name, state) else "Open Settings")

        tap_active = self._tap_active()
        if states["accessibility"] == "granted" and not tap_active:
            self._inactive_polls += 1
        else:
            self._inactive_polls = 0
        show_relaunch = self._can_relaunch and self._inactive_polls >= RELAUNCH_AFTER_POLLS
        self._relaunch.setHidden_(not show_relaunch)
        if show_relaunch:
            text = "Relaunch to finish"
        elif all(state == "granted" for state in states.values()) and tap_active:
            text = "All set"
        else:
            text = "Grant the permissions above"
        self._status.setStringValue_(text)

    def _grant_next(self, name: str, state: str) -> bool:
        """True when the button should show the system prompt, False for Settings."""
        if name == "microphone":
            return state == "undetermined"
        return name not in self._requested

    def _row_clicked(self, name: str) -> None:
        if self._grant_next(name, status(name)):
            self._requested.add(name)
            # The mic prompt takes focus and the window, from a menu-bar app,
            # drops behind other apps when it closes, so bring it back. The
            # other prompt leads to System Settings, which should keep focus.
            request(name, self._front if name == "microphone" else self.refresh)
        else:
            open_settings(name)

    def _front(self) -> None:
        self.refresh()
        window = self._view.window() if self._view is not None else None
        # A window closed during the prompt stays closed.
        if window is not None and window.isVisible():
            AppKit.NSApp.activateIgnoringOtherApps_(True)
            window.makeKeyAndOrderFront_(None)

    def _relaunch_app(self) -> None:
        log.info("relaunching from Settings › General › Permissions")
        cocoa_ui.relaunch()
