"""The dictation hotkeys: which binding each role has, and rebinding them.

Bindings come from config.yaml's `dictation.<role>` keys, else the defaults;
a rebinding is written there. A bad or clashing value falls back to the
default with a message. Both the menu-bar app and the Settings window's
Hotkeys section change them through one `HotkeyBindings`, so validation,
conflict checks and persistence live here only.

Main thread only, except where noted. Listeners are called on the main
thread after any change, including a capture starting or ending.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from PyObjCTools.AppHelper import callAfter, callLater

from snoozy_scribe.dictation.hotkeys import (
    DELETE_KEYCODE,
    Binding,
    HotkeyTap,
    binding_problem,
    display_binding,
    format_binding,
    parse_binding,
)
from snoozy_scribe import settings_store
from snoozy_scribe.listeners import Listeners

log = logging.getLogger(__name__)

DEFAULT_HOLD_KEY = "right_option"
DEFAULT_TOGGLE_HOTKEY = "ctrl+option+d"
# Config key under `dictation:` -> (label, is the hold key, default).
HOTKEY_ROLES = {
    "hotkey": ("Hold to talk", True, DEFAULT_HOLD_KEY),
    "toggle_hotkey": ("Toggle recording", False, DEFAULT_TOGGLE_HOTKEY),
    "add_selection_hotkey": ("Add selected text", False, None),
}
CAPTURE_SECONDS = 10


def _default(role: str) -> Binding | None:
    default = HOTKEY_ROLES[role][2]
    return parse_binding(default) if default else None


def config_hotkeys(config: dict, notify: Callable[[str], None] | None = None) -> dict[str, Binding | None]:
    """Bindings from config.yaml, else the defaults. A bad value, or values
    that clash, fall back to the defaults: logged, and passed to `notify`."""

    def ignored(text: str) -> None:
        log.warning("%s", text)
        if notify is not None:
            notify(text)

    dictation = config.get("dictation") if isinstance(config.get("dictation"), dict) else {}
    hotkeys = {}
    for role, (label, hold, default) in HOTKEY_ROLES.items():
        if role not in dictation:
            hotkeys[role] = _default(role)
            continue
        spec = dictation[role]
        if not spec and default is None:  # an optional hotkey, cleared
            hotkeys[role] = None
            continue
        try:
            binding = parse_binding(spec)
            problem = binding_problem(binding, hold)
        except (ValueError, TypeError, AttributeError) as e:
            problem = str(e)
        if problem:
            ignored(f"Ignored the {label} hotkey in config.yaml ({spec}); using the default.")
            hotkeys[role] = _default(role)
        else:
            hotkeys[role] = binding
    problem = hotkey_conflict(hotkeys)
    if problem:
        ignored(f"Ignored the hotkeys in config.yaml ({problem}); using the defaults.")
        hotkeys = {role: _default(role) for role in HOTKEY_ROLES}
    return hotkeys


def hotkey_dictation_enabled() -> bool:
    """Whether the hold and toggle hotkeys dictate: config.yaml's
    dictation.hotkey_dictation, else on. Read fresh, so a change applies live."""
    return bool(settings_store.get("hotkey_dictation", "dictation", True))


def set_hotkey_dictation(enabled: bool | None) -> None:
    """Save the Settings choice; None deletes it, so the default (on) applies."""
    settings_store.set_override("hotkey_dictation", enabled, "dictation")


def hotkey_conflict(hotkeys: dict[str, Binding | None]) -> str | None:
    seen: dict[Binding, str] = {}
    for role, binding in hotkeys.items():
        if binding is None:
            continue
        if binding in seen:
            first, second = HOTKEY_ROLES[seen[binding]][0], HOTKEY_ROLES[role][0]
            return f"{display_binding(binding)} is bound to both {first} and {second}"
        seen[binding] = role
    return None


class HotkeyBindings:
    """The current bindings, applied to `tap`.

    `handlers` maps each press role (all but "hotkey") to its callable.
    `can_capture()` returns why a capture can't start now, or None.
    `prompt(text)` shows the "press a key" prompt; `notify(text)` a result.
    Bad or clashing bindings in config.yaml fall back to the defaults, with
    a message.
    """

    def __init__(
        self,
        config: dict,
        tap: HotkeyTap,
        handlers: dict[str, Callable[[], None]],
        can_capture: Callable[[], str | None],
        prompt: Callable[[str], None],
        notify: Callable[[str], None],
    ) -> None:
        self._tap = tap
        self._handlers = handlers
        self._can_capture = can_capture
        self._prompt = prompt
        self._notify = notify
        self._listeners = Listeners()
        # Bumped per capture, so a superseded capture's result is ignored.
        self._serial = 0
        # The role being captured, or None.
        self.capturing_role: str | None = None
        self._bindings = config_hotkeys(config, lambda text: callAfter(self._notify, text))
        self._apply()

    # --- reading -------------------------------------------------------------

    def binding(self, role: str) -> Binding | None:
        return self._bindings[role]

    def add_listener(self, fn: Callable[[], None]) -> None:
        self._listeners.add(fn)

    def remove_listener(self, fn: Callable[[], None]) -> None:
        self._listeners.remove(fn)

    def _changed(self) -> None:
        self._listeners.notify()

    # --- changing ------------------------------------------------------------

    def capture(self, role: str, inline: bool = False) -> None:
        """Bind `role` to the next key or button press.

        `inline` (Settings): the caller shows the prompt from
        `capturing_role`, so `prompt` isn't used.
        """
        label, hold, _default = HOTKEY_ROLES[role]
        refusal = self._can_capture()
        if refusal:
            self._notify(refusal)
            return
        self._serial += 1
        serial = self._serial
        if self._tap.capturing:
            self._tap.cancel_capture()
        self.capturing_role = role
        if not inline:
            text = f"Press a key or mouse button for {label}. Esc cancels"
            if role == "add_selection_hotkey":
                text += ", ⌫ clears"
            self._prompt(text + ".")
        # Not rumps.Timer: its first fire is immediate, not after the interval.
        callLater(CAPTURE_SECONDS, self._timed_out, serial)
        self._tap.capture(hold, lambda b: callAfter(self._captured, serial, role, b))
        self._changed()

    def cancel(self) -> None:
        """Stop a capture in progress, if any (reported as unchanged)."""
        if self.capturing_role is not None and self._tap.capturing:
            self._tap.cancel_capture()

    def clear(self, role: str) -> None:
        """Unbind an optional hotkey."""
        if HOTKEY_ROLES[role][2] is not None:
            raise ValueError(f"{role} can't be cleared")
        self._set(role, None)

    def reset(self) -> None:
        for role in HOTKEY_ROLES:
            settings_store.set_override(role, None, "dictation")
        self._bindings = {role: _default(role) for role in HOTKEY_ROLES}
        self._apply()
        self._notify("Hotkeys reset to defaults.")
        self._changed()

    def _captured(self, serial: int, role: str, binding: Binding | None) -> None:
        if serial != self._serial:
            return  # replaced by a newer capture
        self._serial += 1  # disarm the timeout
        self.capturing_role = None
        label, hold, _default = HOTKEY_ROLES[role]
        if binding is None:
            self._notify(f"{label} hotkey unchanged.")
        elif role == "add_selection_hotkey" and binding == Binding("key", DELETE_KEYCODE):
            self._set(role, None)
            return
        else:
            problem = binding_problem(binding, hold)
            if problem:
                self._notify(f"Can't use {display_binding(binding)}: {problem}.")
            else:
                self._set(role, binding)
                return
        self._changed()

    def _set(self, role: str, binding: Binding | None) -> None:
        label = HOTKEY_ROLES[role][0]
        bindings = {**self._bindings, role: binding}
        problem = hotkey_conflict(bindings)
        if problem:
            self._notify(f"Not changed: {problem}.")
            self._changed()
            return
        self._bindings = bindings
        self._apply()
        spec = format_binding(binding) if binding else None
        settings_store.set_override(role, spec, "dictation")
        log.info("bound %s to %s", role, spec)
        self._notify(f"{label}: {display_binding(binding)}")
        self._changed()

    def _timed_out(self, serial: int) -> None:
        if serial == self._serial and self._tap.capturing:
            self._tap.cancel_capture()

    def _apply(self) -> None:
        presses = {
            self._bindings[role]: handler
            for role, handler in self._handlers.items()
            if self._bindings[role] is not None
        }
        self._tap.set_bindings(self._bindings["hotkey"], presses)
