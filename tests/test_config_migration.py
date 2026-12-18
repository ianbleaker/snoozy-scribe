"""config_migration.migrate_to_sparse(): seeded values stripped, the state's
Settings, server and hotkey choices moved into config.yaml, once."""

import copy
import json

import pytest
import yaml

from snoozy_scribe import config_migration
from snoozy_scribe.config_migration import BACKUP_PATH, MIGRATED_KEY, OLD_SEEDED_CLEANUP_MODEL, SEEDED
from snoozy_scribe.dictation.state import STATE_PATH, load_state


@pytest.fixture
def migrate(store):
    """Write config.yaml (None: no file) and the state, run the migration,
    return (config.yaml as read, or None when absent; the state)."""
    BACKUP_PATH.unlink(missing_ok=True)

    def run(config=None, state=None, text=None):
        if text is not None:
            store.write_text(text)
        elif config is None:
            store.unlink(missing_ok=True)
        else:
            store.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
        STATE_PATH.write_text(json.dumps(state or {}))
        config_migration.migrate_to_sparse()
        result = (yaml.safe_load(store.read_text()) or {}) if store.exists() else None
        return result, load_state()

    yield run
    BACKUP_PATH.unlink(missing_ok=True)


def seeded(**changes):
    config = copy.deepcopy(SEEDED)
    for key, value in changes.items():
        config[key] = value
    return config


def test_full_seeded_file_becomes_empty_with_a_backup(migrate):
    result, state = migrate(seeded())
    assert result == {}
    assert yaml.safe_load(BACKUP_PATH.read_text()) == SEEDED
    assert state == {MIGRATED_KEY: True}


def test_missing_file_stays_missing(migrate):
    result, state = migrate(None, {})
    assert result is None
    assert not BACKUP_PATH.exists()
    assert state[MIGRATED_KEY] is True


def test_seeded_language_stripped_but_settings_language_kept(migrate):
    assert "language" not in migrate(seeded())[0]
    result, _ = migrate(seeded(), {"settings": {"language": "de"}})
    assert result == {"language": "de"}


def test_settings_auto_language_removes_it(migrate):
    result, _ = migrate(seeded(language="fr"), {"settings": {"language": "auto"}})
    assert "language" not in result


def test_old_seeded_qwen_dropped_but_a_settings_pick_kept(migrate):
    config = seeded()
    config["dictation"]["cleanup_model"] = OLD_SEEDED_CLEANUP_MODEL
    config["transcript_cleanup"]["model"] = OLD_SEEDED_CLEANUP_MODEL
    assert migrate(config)[0] == {}
    result, _ = migrate(config, {"settings": {"dictation": {"cleanup_model": OLD_SEEDED_CLEANUP_MODEL}}})
    assert result == {"dictation": {"cleanup_model": OLD_SEEDED_CLEANUP_MODEL}}


def test_hand_changed_values_kept(migrate):
    config = seeded(merge_gap_ms=1500, speaker_map={"bob": "Bob"})
    config["dictation"]["history_size"] = 50
    config["dictation"]["inline_fillers"] = {"en": ["um"]}
    result, _ = migrate(config)
    assert result == {
        "speaker_map": {"bob": "Bob"},
        "merge_gap_ms": 1500,
        "dictation": {"inline_fillers": {"en": ["um"]}, "history_size": 50},
    }


def test_bool_not_stripped_as_a_number(migrate):
    result, _ = migrate(seeded(keep_awake=1))
    assert result == {"keep_awake": 1}


def test_dictation_override_merges_one_level(migrate):
    config = seeded()
    config["dictation"]["history_size"] = 50
    result, _ = migrate(config, {"settings": {"dictation": {"cleanup": False}}})
    assert result == {"dictation": {"history_size": 50, "cleanup": False}}


def test_speaker_map_override_replaces_whole(migrate):
    result, _ = migrate(seeded(speaker_map={"a": "A", "b": "B"}), {"settings": {"speaker_map": {"c": "C"}}})
    assert result == {"speaker_map": {"c": "C"}}


def test_server_state_merged(migrate):
    config = seeded()
    config["server"].update(
        port=1234,
        endpoints={"chat": False, "tts": False},
        sampling_overrides={"org/a": {"temperature": 0.5, "top_p": 0.9}, "org/b": {"top_k": 20}},
        models={"chat": "org/config-chat"},
    )
    state = {
        "server": {
            "api_key": "secret",
            "added": {"chat": ["org/added"]},
            "enabled": True,
            "endpoints": {"chat": True},
            "sampling_overrides": {"org/a": {"temperature": 0.7}, "org/b": {}},
            "models": {"tts": None},
            "model_idle": {"org/a": "pinned"},
        }
    }
    result, saved = migrate(config, state)
    assert result == {
        "server": {
            "port": 1234,
            "endpoints": {"chat": True, "tts": False},
            "sampling_overrides": {"org/a": {"temperature": 0.7}},
            "models": {"chat": "org/config-chat", "tts": None},
            "enabled": True,
            "model_idle": {"org/a": "pinned"},
        }
    }
    assert saved == {"server": {"api_key": "secret"}, MIGRATED_KEY: True}


def test_server_without_api_key_is_removed_from_state(migrate):
    _, saved = migrate(seeded(), {"server": {"enabled": True}, "appearance": {"theme": "dark"}})
    assert saved == {"appearance": {"theme": "dark"}, MIGRATED_KEY: True}


def test_hotkeys_moved(migrate):
    config = seeded()
    config["dictation"]["add_selection_hotkey"] = "ctrl+option+a"
    state = {
        "hotkeys": {"toggle_hotkey": "ctrl+option+t", "add_selection_hotkey": None},
        "hotkey_dictation": False,
        "vocabularies": ["base"],
    }
    result, saved = migrate(config, state)
    assert result == {"dictation": {"toggle_hotkey": "ctrl+option+t", "hotkey_dictation": False}}
    assert saved == {"vocabularies": ["base"], MIGRATED_KEY: True}


def test_second_run_is_a_no_op(migrate, store):
    migrate(seeded())
    store.write_text("language: en\n")
    config_migration.migrate_to_sparse()
    assert store.read_text() == "language: en\n"


def test_invalid_yaml_changes_nothing(migrate, store):
    result_text = "dictation: [unclosed\n"
    with pytest.raises(yaml.YAMLError):
        yaml.safe_load(result_text)
    store.write_text(result_text)
    STATE_PATH.write_text(json.dumps({"settings": {"language": "de"}}))
    config_migration.migrate_to_sparse()
    assert store.read_text() == result_text
    assert load_state() == {"settings": {"language": "de"}}
    assert not BACKUP_PATH.exists()


def test_migration_finished_while_waiting_for_the_lock_is_not_redone(migrate, store, monkeypatch):
    import contextlib

    from snoozy_scribe import settings_store
    from snoozy_scribe.dictation.state import update_state

    store.write_text("language: en\n")
    STATE_PATH.write_text("{}")
    real = settings_store.locked

    @contextlib.contextmanager
    def other_process_got_there_first():
        update_state(**{MIGRATED_KEY: True})
        with real():
            yield

    monkeypatch.setattr(settings_store, "locked", other_process_got_there_first)
    config_migration.migrate_to_sparse()
    assert store.read_text() == "language: en\n"
    assert not BACKUP_PATH.exists()
