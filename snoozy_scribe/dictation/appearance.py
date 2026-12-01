"""Theme, glass strength and pill colours (Settings › Appearance).

Kept in data/dictation-state.json as one `appearance` dict, merged whole on
every write. Main thread only; listeners are called after any change.
Colour values live in the app's asset catalog (Pill<Id> colour sets), never
in code; without the catalog the system colours below stand in.
"""

from __future__ import annotations

from collections.abc import Callable

import AppKit

from snoozy_scribe import cocoa_ui
from snoozy_scribe.dictation.state import load_state, update_state

THEMES = ("system", "light", "dark")
COLOR_IDS = ("accent", "pink", "red", "orange", "mint", "sky", "graphite")
DEFAULTS = {
    "theme": "system",
    "glass": 60,
    "recording_color": "accent",
    "transcribing_color": "sky",
    "message_glow": False,
    "message_glow_color": "accent",
}
_FALLBACKS = {
    "pink": "systemPinkColor",
    "red": "systemRedColor",
    "orange": "systemOrangeColor",
    "mint": "systemMintColor",
    "sky": "systemCyanColor",
    "graphite": "systemGrayColor",
}


def color(color_id: str):
    """The NSColor for a pill colour id (unknown ids get the accent)."""
    if color_id not in _FALLBACKS:
        return AppKit.NSColor.controlAccentColor()
    named = AppKit.NSColor.colorNamed_("Pill" + color_id.capitalize())
    return named if named is not None else getattr(AppKit.NSColor, _FALLBACKS[color_id])()


def _valid(key: str, value) -> bool:
    if key == "theme":
        return value in THEMES
    if key == "glass":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 100
    if key == "message_glow":
        return isinstance(value, bool)
    return value in COLOR_IDS


class AppearanceSettings:
    """Reads the saved choices and applies the theme and glass at once."""

    def __init__(self) -> None:
        self._listeners: list[Callable[[], None]] = []
        saved = load_state().get("appearance")
        saved = saved if isinstance(saved, dict) else {}
        self._values = {key: saved[key] if _valid(key, saved.get(key)) else default for key, default in DEFAULTS.items()}
        self._apply()

    def __getattr__(self, key: str):
        values = self.__dict__.get("_values")
        if values is not None and key in values:
            return values[key]
        raise AttributeError(key)

    def add_listener(self, fn: Callable[[], None]) -> None:
        self._listeners.append(fn)

    def remove_listener(self, fn: Callable[[], None]) -> None:
        if fn in self._listeners:
            self._listeners.remove(fn)

    def set(self, **changes) -> None:
        for key, value in changes.items():
            if key not in DEFAULTS or not _valid(key, value):
                raise ValueError(f"bad appearance setting {key}={value!r}")
        self._values.update(changes)
        saved = load_state().get("appearance")
        saved = saved if isinstance(saved, dict) else {}
        saved.update(changes)
        update_state(appearance=saved)
        self._apply()
        for fn in list(self._listeners):
            fn()

    def _apply(self) -> None:
        cocoa_ui.set_glass(self._values["glass"])
        name = {"light": AppKit.NSAppearanceNameAqua, "dark": AppKit.NSAppearanceNameDarkAqua}.get(self._values["theme"])
        appearance = AppKit.NSAppearance.appearanceNamed_(name) if name else None
        AppKit.NSApplication.sharedApplication().setAppearance_(appearance)
