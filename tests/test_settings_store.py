"""settings_store.update(): the locked re-read, change, atomic write of the
default config.yaml, and is_set()/without()."""

import pytest
import yaml

from snoozy_scribe import settings_store
from snoozy_scribe.config import ConfigError


def _read(path):
    return yaml.safe_load(path.read_text()) or {}


def test_update_round_trip(store):
    store.write_text("")
    settings_store.update(lambda c: c.setdefault("dictation", {}).update(cleanup=False))
    settings_store.update(lambda c: c.update(language="de"))
    assert _read(store) == {"dictation": {"cleanup": False}, "language": "de"}
    assert settings_store.read_store() == {"dictation": {"cleanup": False}, "language": "de"}


def test_update_drops_empty_sections_but_keeps_nulls(store):
    store.write_text(yaml.safe_dump({"dictation": {"cleanup": False}, "server": {"models": {"tts": None}}}))
    settings_store.update(lambda c: c["dictation"].pop("cleanup"))
    assert _read(store) == {"server": {"models": {"tts": None}}}
    assert "dictation" not in store.read_text()


def test_update_creates_missing_file(store):
    store.unlink(missing_ok=True)
    assert settings_store.read_store() == {}
    settings_store.update(lambda c: c.update(keep_awake=False))
    assert _read(store) == {"keep_awake": False}


def test_update_refuses_invalid_yaml(store):
    store.write_text("dictation: [unclosed\n")
    before = store.read_text()
    with pytest.raises(ConfigError):
        settings_store.update(lambda c: c.update(keep_awake=False))
    assert store.read_text() == before


def test_hand_edit_between_updates_survives(store):
    store.write_text("")
    settings_store.update(lambda c: c.update(keep_awake=False))
    # A hand edit, as an editor would save it.
    store.write_text(store.read_text() + "merge_gap_ms: 1500\n")
    settings_store.update(lambda c: c.update(save_gui_log=False))
    assert _read(store) == {"keep_awake": False, "merge_gap_ms": 1500, "save_gui_log": False}


def test_is_set(store):
    store.write_text(yaml.safe_dump({"language": "de", "dictation": {"cleanup": False}}))
    assert settings_store.is_set("language")
    assert settings_store.is_set("cleanup", "dictation")
    assert not settings_store.is_set("history_size", "dictation")
    assert not settings_store.is_set("cleanup", "notifications")
    store.write_text("dictation: [unclosed\n")
    assert not settings_store.is_set("language")


def test_without(store):
    store.write_text(yaml.safe_dump({"language": "de", "dictation": {"cleanup": False, "history_size": 5}}))
    assert settings_store.without("cleanup", "dictation")["dictation"] == {"history_size": 5}
    assert "language" not in settings_store.without("language")


def test_effective_config_missing_default_is_empty(store, tmp_path):
    store.unlink(missing_ok=True)
    assert settings_store.effective_config() == {}
    with pytest.raises(ConfigError):
        settings_store.effective_config(tmp_path / "absent.yaml")


def test_effective_config_drops_auto_language(store):
    store.write_text("language: auto\nkeep_awake: false\n")
    assert settings_store.effective_config() == {"keep_awake": False}


def test_set_override_writes_and_deletes(store):
    store.write_text("")
    calls = []

    def listener():
        calls.append(1)

    settings_store.add_listener(listener)
    try:
        settings_store.set_override("cleanup", False, "dictation")
        assert _read(store) == {"dictation": {"cleanup": False}}
        settings_store.set_override("cleanup", None, "dictation")
        assert _read(store) == {}
    finally:
        settings_store.remove_listener(listener)
    assert len(calls) == 2


def test_set_override_on_invalid_yaml_logs_and_skips(store, caplog):
    store.write_text("dictation: [unclosed\n")
    calls = []

    def listener():
        calls.append(1)

    settings_store.add_listener(listener)
    try:
        settings_store.set_override("keep_awake", False)
    finally:
        settings_store.remove_listener(listener)
    assert store.read_text() == "dictation: [unclosed\n"
    assert "couldn't save keep_awake" in caplog.text
    assert calls == []
