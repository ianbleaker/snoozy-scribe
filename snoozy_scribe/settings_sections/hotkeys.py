"""Settings › Hotkeys: the hotkey dictation switch, and the dictation
hotkeys, rebound by pressing the new key.

All validation and saving is HotkeyBindings'; this section only shows the
bindings and starts captures. Main thread only.
"""

from __future__ import annotations

import AppKit

from snoozy_scribe import cocoa_ui
from snoozy_scribe.dictation.hotkey_bindings import (
    HOTKEY_ROLES,
    HotkeyBindings,
    hotkey_dictation_enabled,
    set_hotkey_dictation,
)
from snoozy_scribe.dictation.hotkeys import display_binding

CAPTURE_TEXT = "Press a key or mouse button… Esc cancels"


class HotkeysSection:
    title = "Hotkeys"
    symbol = "keyboard"

    def __init__(self, bindings: HotkeyBindings, config: dict) -> None:
        self._bindings = bindings
        self._config = config
        self._switch: AppKit.NSSwitch | None = None
        self._targets: list = []
        self._values: dict[str, AppKit.NSTextField] = {}
        self._clear: AppKit.NSButton | None = None

    def build(self):
        self._switch = AppKit.NSSwitch.alloc().init()
        switch_target = cocoa_ui.ActionTarget(lambda _s: set_hotkey_dictation(bool(self._switch.state())))
        self._targets.append(switch_target)
        self._switch.setTarget_(switch_target)
        self._switch.setAction_("perform:")
        rows = [cocoa_ui.row("Hotkey dictation", self._switch)]
        for role, (label, _hold, default) in HOTKEY_ROLES.items():
            value = cocoa_ui.label("", secondary=True)
            value.setFont_(AppKit.NSFont.monospacedDigitSystemFontOfSize_weight_(13, AppKit.NSFontWeightRegular))
            self._values[role] = value
            controls = [value, cocoa_ui.button("Change…", lambda _s, r=role: self._bindings.capture(r, inline=True), self._targets)]
            if default is None:
                self._clear = cocoa_ui.button("Clear", lambda _s, r=role: self._bindings.clear(r), self._targets)
                controls.append(self._clear)
            rows.append(cocoa_ui.row(label, *controls))
        group = cocoa_ui.group(
            rows,
            heading="Dictation hotkeys",
            help="Off ignores the hold and toggle hotkeys. Other apps can still dictate through the model server. "
            "Hold to talk takes a modifier, key or mouse button held down; the others take a key, chord or button. "
            "Choices here override config.yaml.",
        )
        reset = cocoa_ui.button("Reset to config defaults", lambda _s: self._reset(), self._targets)
        self._refresh()
        return self._column(group, reset)

    @staticmethod
    def _column(group, reset):
        column = cocoa_ui.stack([group, reset], spacing=16)
        group.setTranslatesAutoresizingMaskIntoConstraints_(False)
        group.leadingAnchor().constraintEqualToAnchor_(column.leadingAnchor()).setActive_(True)
        group.trailingAnchor().constraintEqualToAnchor_(column.trailingAnchor()).setActive_(True)
        return column

    def _reset(self) -> None:
        set_hotkey_dictation(None)
        self._bindings.reset()
        self._refresh()

    def did_show(self) -> None:
        self._bindings.add_listener(self._refresh)
        self._refresh()

    def did_hide(self) -> None:
        self._bindings.remove_listener(self._refresh)
        self._bindings.cancel()

    def _refresh(self) -> None:
        if self._switch is not None:
            on = hotkey_dictation_enabled(self._config)
            self._switch.setState_(AppKit.NSControlStateValueOn if on else AppKit.NSControlStateValueOff)
        capturing = self._bindings.capturing_role
        for role, value in self._values.items():
            if role == capturing:
                value.setStringValue_(CAPTURE_TEXT)
                value.setTextColor_(AppKit.NSColor.controlAccentColor())
            else:
                value.setStringValue_(display_binding(self._bindings.binding(role)))
                value.setTextColor_(AppKit.NSColor.secondaryLabelColor())
        if self._clear is not None:
            self._clear.setEnabled_(self._bindings.binding("add_selection_hotkey") is not None)
