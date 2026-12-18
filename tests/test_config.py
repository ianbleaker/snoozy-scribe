"""config.DEFAULTS, setting() and load_config (errors, caching)."""

import os
from pathlib import Path

import pytest
import yaml

from snoozy_scribe import config
from snoozy_scribe.config import DEFAULTS, ConfigError, load_config, per_language, setting

EXAMPLE = Path(config.__file__).parent / "defaults" / "config.example.yaml"


def _leaves(table, prefix=()):
    for key, value in table.items():
        if isinstance(value, dict):
            yield from _leaves(value, prefix + (key,))
        else:
            yield prefix + (key,), value


@pytest.mark.parametrize("path,value", list(_leaves(DEFAULTS)), ids=lambda p: ".".join(p) if isinstance(p, tuple) else None)
def test_defaults_match_example(path, value):
    node = yaml.safe_load(EXAMPLE.read_text())
    for key in path[:-1]:
        node = node[key]
    if value is None:
        # A None default means "unset"; the example leaves it commented out.
        assert node.get(path[-1]) is None
    else:
        assert node[path[-1]] == value


# Uncommented example values whose defaults live in code outside DEFAULTS.
def _code_defaults():
    from snoozy_scribe import paths
    from snoozy_scribe.dictation.hotkey_bindings import HOTKEY_ROLES
    from snoozy_scribe.server import models

    return {
        ("output_dir",): paths.DEFAULT_OUTPUT_DIR,
        ("input_dir",): paths.DEFAULT_INPUT_DIR,
        ("dictation", "hotkey"): HOTKEY_ROLES["hotkey"][2],
        ("dictation", "toggle_hotkey"): HOTKEY_ROLES["toggle_hotkey"][2],
        # hotkey_bindings.hotkey_dictation_enabled() and dictate.py's overlay read.
        ("dictation", "hotkey_dictation"): True,
        ("dictation", "overlay"): True,
        # server.models.enabled(), lan_access(), allow_over_memory().
        ("server", "enabled"): False,
        ("server", "lan_access"): False,
        ("server", "port"): models.DEFAULT_PORT,
        ("server", "idle_minutes"): models.DEFAULT_IDLE_MINUTES,
        ("server", "allow_over_memory"): False,
    }


# Sections whose keys are separate settings; any other value is one setting.
_SECTIONS = ("dictation", "transcript_cleanup", "notifications", "server")


def _example_leaves():
    for key, value in yaml.safe_load(EXAMPLE.read_text()).items():
        if key in _SECTIONS:
            for inner, inner_value in value.items():
                yield (key, inner), inner_value
        else:
            yield (key,), value


@pytest.mark.parametrize("path,value", list(_example_leaves()), ids=lambda p: ".".join(p) if isinstance(p, tuple) else None)
def test_example_matches_defaults(path, value):
    """config.example.yaml is a reference: each uncommented value is its default."""
    code = _code_defaults()
    if path in code:
        assert value == code[path]
        return
    node = DEFAULTS
    for key in path:
        assert isinstance(node, dict) and key in node, f"{'.'.join(path)} has no package default"
        node = node[key]
    assert value == node


def test_setting_present_value_wins():
    assert setting({"timestamp_mode": "clock"}, "timestamp_mode") == "clock"
    assert setting({"dictation": {"history_size": 5}}, "history_size", "dictation") == 5


def test_setting_falls_back_to_default():
    assert setting({}, "vad_min_silence_ms") == 800
    assert setting({"dictation": {}}, "history_size", "dictation") == 20
    assert setting({"dictation": None}, "cleanup", "dictation") is True
    assert setting({}, "keep_awake") is True


def test_setting_unknown_key_raises():
    with pytest.raises(KeyError):
        setting({}, "no_such_key")
    with pytest.raises(KeyError):
        setting({}, "no_such_key", "dictation")


def test_load_config_missing(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "absent.yaml")


def test_load_config_invalid_yaml(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("key: [unclosed\n")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(path)


def test_load_config_not_a_mapping(tmp_path):
    path = tmp_path / "list.yaml"
    path.write_text("- a\n- b\n")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(path)


def test_load_config_empty_is_empty_mapping(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("")
    assert load_config(path) == {}


def test_load_config_parses_once(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text("a: 1\n")
    calls = []
    real = config.yaml.safe_load

    def counting(text):
        calls.append(text)
        return real(text)

    monkeypatch.setattr(config.yaml, "safe_load", counting)
    assert load_config(path) == {"a": 1}
    assert load_config(path) == {"a": 1}
    assert len(calls) == 1


def test_load_config_returns_a_copy(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("dictation:\n  cleanup: true\n")
    first = load_config(path)
    first["dictation"]["cleanup"] = False
    first["extra"] = 1
    assert load_config(path) == {"dictation": {"cleanup": True}}


def test_load_config_rereads_after_change(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("a: 1\n")
    assert load_config(path) == {"a": 1}
    path.write_text("a: 2\n")
    t = path.stat().st_mtime_ns
    os.utime(path, ns=(t, t + 1_000_000))
    assert load_config(path) == {"a": 2}


def test_load_config_bad_yaml_not_cached(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("key: [unclosed\n")
    for _ in range(2):
        with pytest.raises(ConfigError, match="not valid YAML"):
            load_config(path)


def test_load_config_missing_after_load(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("a: 1\n")
    load_config(path)
    path.unlink()
    with pytest.raises(ConfigError, match="not found"):
        load_config(path)


def test_transcription_settings_defaults():
    from snoozy_scribe import paths
    from snoozy_scribe.config import transcription_settings

    s = transcription_settings({})
    assert s.whisper_model is None and s.language is None
    assert s.input_dir == paths.resolve(paths.DEFAULT_INPUT_DIR)
    assert s.output_dir == paths.resolve(paths.DEFAULT_OUTPUT_DIR)
    assert s.timestamp_mode == "elapsed"
    assert (s.show_inaudible_placeholders, s.show_bleed_markers, s.save_gui_log) == (False, False, True)


def test_transcription_settings_values_and_paths(tmp_path):
    from snoozy_scribe import paths
    from snoozy_scribe.config import transcription_settings

    s = transcription_settings(
        {
            "whisper_model": "a/b",
            "language": "en",
            "input_dir": "./data/in",
            "output_dir": str(tmp_path),
            "timestamp_mode": "clock",
            "save_gui_log": False,
        }
    )
    assert (s.whisper_model, s.language, s.timestamp_mode, s.save_gui_log) == ("a/b", "en", "clock", False)
    assert s.input_dir == paths.resolve("./data/in")
    assert s.output_dir == tmp_path


def test_transcription_settings_bad_timestamp_mode():
    from snoozy_scribe.config import transcription_settings

    with pytest.raises(ConfigError, match="timestamp_mode"):
        transcription_settings({"timestamp_mode": "wall"})


def test_effective_config_or_empty_warns_once(caplog):
    from snoozy_scribe import paths, settings_store

    config_path = paths.DEFAULT_CONFIG_PATH
    saved = config_path.read_text() if config_path.exists() else None
    try:
        config_path.write_text("key: [unclosed\n")
        with caplog.at_level("WARNING", logger="snoozy_scribe.settings_store"):
            assert settings_store.effective_config_or_empty() == {}
            assert settings_store.effective_config_or_empty() == {}
        assert len(caplog.records) == 1
        config_path.write_text("{}\n")
        assert settings_store.effective_config_or_empty() == {}
        config_path.write_text("key: [unclosed\n")
        with caplog.at_level("WARNING", logger="snoozy_scribe.settings_store"):
            settings_store.effective_config_or_empty()
        assert len(caplog.records) == 2
    finally:
        if saved is None:
            config_path.unlink(missing_ok=True)
        else:
            config_path.write_text(saved)


def test_tuning_key_falls_back_to_default():
    assert setting({}, "merge_gap_ms") == 2000
    assert setting({}, "best_of") is None
    assert setting({"transcript_cleanup": None}, "max_drop_words", "transcript_cleanup") == 6


def test_tuning_key_explicit_value_wins():
    assert setting({"bleed_level_gap_db": 7.5}, "bleed_level_gap_db") == 7.5
    assert setting({"filler_words": []}, "filler_words") == []
    assert setting({"dictation": {"inline_fillers": {"en": ["hm"]}}}, "inline_fillers", "dictation") == {"en": ["hm"]}


def test_list_default_not_aliased():
    words = setting({}, "filler_words")
    words.append("added")
    fillers = setting({}, "inline_fillers", "dictation")
    fillers["en"].clear()
    assert "added" not in DEFAULTS["filler_words"]
    assert DEFAULTS["dictation"]["inline_fillers"]["en"]


def test_per_language_defaults():
    assert per_language({}, "inline_fillers") == DEFAULTS["dictation"]["inline_fillers"]
    assert per_language({"dictation": None}, "filler_preambles") == DEFAULTS["dictation"]["filler_preambles"]
    assert per_language({"dictation": {"inline_fillers": None}}, "inline_fillers") == DEFAULTS["dictation"]["inline_fillers"]


def test_per_language_entry_replaces_only_its_language():
    fillers = per_language({"dictation": {"inline_fillers": {"de": []}}}, "inline_fillers")
    assert fillers["de"] == []
    assert fillers["en"] == DEFAULTS["dictation"]["inline_fillers"]["en"]


def test_per_language_legacy_flat_list_is_english():
    fillers = per_language({"dictation": {"inline_fillers": ["hm"]}}, "inline_fillers")
    assert fillers["en"] == ["hm"]
    assert fillers["de"] == DEFAULTS["dictation"]["inline_fillers"]["de"]


def test_per_language_codes_lowercased():
    fillers = per_language({"dictation": {"inline_fillers": {"FR": ["euh"]}}}, "inline_fillers")
    assert fillers["fr"] == ["euh"]
    assert "FR" not in fillers


def test_per_language_not_aliased():
    fillers = per_language({}, "inline_fillers")
    fillers["en"].clear()
    fillers["de"] = []
    assert DEFAULTS["dictation"]["inline_fillers"]["en"]
    assert DEFAULTS["dictation"]["inline_fillers"]["de"]


def test_per_language_empty_preamble_turns_it_off():
    preambles = per_language({"dictation": {"filler_preambles": {"en": ""}}}, "filler_preambles")
    assert preambles["en"] == ""
    assert preambles["de"] == DEFAULTS["dictation"]["filler_preambles"]["de"]
