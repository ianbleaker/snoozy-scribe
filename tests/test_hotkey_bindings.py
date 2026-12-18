"""hotkey_bindings.config_hotkeys(): config.yaml's bindings, with bad or
clashing values falling back to the defaults; and the hotkey dictation
switch stored in config.yaml."""

import yaml

from snoozy_scribe.dictation import hotkey_bindings
from snoozy_scribe.dictation.hotkey_bindings import HOTKEY_ROLES, config_hotkeys
from snoozy_scribe.dictation.hotkeys import parse_binding

DEFAULTS = {role: parse_binding(d) if d else None for role, (_l, _h, d) in HOTKEY_ROLES.items()}


def test_absent_keys_give_the_defaults():
    assert config_hotkeys({}) == DEFAULTS


def test_configured_bindings_are_used():
    found = config_hotkeys({"dictation": {"toggle_hotkey": "ctrl+option+t", "add_selection_hotkey": "ctrl+option+a"}})
    assert found["toggle_hotkey"] == parse_binding("ctrl+option+t")
    assert found["add_selection_hotkey"] == parse_binding("ctrl+option+a")
    assert found["hotkey"] == DEFAULTS["hotkey"]


def test_a_bad_value_falls_back_with_a_message():
    messages = []
    found = config_hotkeys({"dictation": {"hotkey": "bogus+", "toggle_hotkey": ""}}, messages.append)
    assert found == DEFAULTS
    assert messages == [
        "Ignored the Hold to talk hotkey in config.yaml (bogus+); using the default.",
        "Ignored the Toggle recording hotkey in config.yaml (); using the default.",
    ]


def test_clashing_values_fall_back_to_the_defaults():
    messages = []
    found = config_hotkeys({"dictation": {"toggle_hotkey": "ctrl+option+a", "add_selection_hotkey": "ctrl+option+a"}},
                           messages.append)
    assert found == DEFAULTS
    assert len(messages) == 1 and messages[0].startswith("Ignored the hotkeys in config.yaml (")


def test_hotkey_dictation_switch_lives_in_config(store):
    store.write_text("")
    assert hotkey_bindings.hotkey_dictation_enabled() is True
    hotkey_bindings.set_hotkey_dictation(False)
    assert yaml.safe_load(store.read_text()) == {"dictation": {"hotkey_dictation": False}}
    assert hotkey_bindings.hotkey_dictation_enabled() is False
    hotkey_bindings.set_hotkey_dictation(None)
    assert hotkey_bindings.hotkey_dictation_enabled() is True
