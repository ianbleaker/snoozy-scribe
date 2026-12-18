"""server/models.server_choice and update_server_state: state > config > default,
with the stricter config checks for security switches kept."""

import pytest

from snoozy_scribe.server import models


def test_state_beats_config(server):
    server(state={"enabled": False}, config={"enabled": True})
    assert models.enabled() is False
    server(state={"lan_access": False}, config={"lan_access": True})
    assert models.lan_access() is False


def test_config_security_switches_need_real_true(server):
    server(config={"lan_access": "yes", "allow_over_memory": 1})
    assert models.lan_access() is False
    assert models.allow_over_memory() is False
    server(config={"lan_access": True, "allow_over_memory": True})
    assert models.lan_access() is True
    assert models.allow_over_memory() is True


def test_state_lan_access_true_is_on(server):
    server(state={"lan_access": True})
    assert models.lan_access() is True


def test_enabled_with_no_keys_is_off(server):
    server()
    assert models.enabled() is False


def test_endpoint_disabled_in_config(server):
    server(config={"endpoints": {"chat": False}})
    assert models.endpoint_enabled("chat") is False
    assert models.endpoint_enabled("tts") is True
    server(state={"endpoints": {"chat": True}}, config={"endpoints": {"chat": False}})
    assert models.endpoint_enabled("chat") is True
    # A state endpoints dict without the name still falls back to config.
    server(state={"endpoints": {"tts": True}}, config={"endpoints": {"chat": False}})
    assert models.endpoint_enabled("chat") is False


def test_assigned_state_null_is_none(server):
    server(state={"models": {"chat": None}}, config={"models": {"chat": "a/b"}})
    assert models.assigned("chat") is None


def test_update_server_state_writes_whole_dict(server):
    server(state={"api_key": "k", "enabled": False})
    models.update_server_state(lambda saved: saved.update(enabled=True))
    assert models.server_state() == {"api_key": "k", "enabled": True}
    models.set_endpoint_enabled("chat", False)
    assert models.server_state()["endpoints"] == {"chat": False}


def test_state_beats_config_for_port_lan_port_origins_idle(server):
    server(
        state={"port": 9100, "lan_port": 9200, "allowed_origins": ["http://a.test/"], "idle_minutes": 3},
        config={"port": 8100, "lan_port": 8200, "allowed_origins": ["http://b.test"], "idle_minutes": 30},
    )
    assert models.port() == 9100
    assert models.lan_port() == 9200
    assert models.allowed_origins() == ["http://a.test"]
    assert models.idle_minutes() == 3


def test_config_used_when_state_unset(server):
    server(config={"port": 8100, "allowed_origins": ["http://b.test"], "idle_minutes": 30})
    assert models.port() == 8100
    assert models.lan_port() == 8101
    assert models.allowed_origins() == ["http://b.test"]
    assert models.idle_minutes() == 30


def test_invalid_state_value_falls_back_to_default(server):
    server(
        state={"port": "nope", "lan_port": "nope", "allowed_origins": "http://a.test", "idle_minutes": "soon"},
        config={"port": 8100, "lan_port": 8200, "allowed_origins": ["http://b.test"], "idle_minutes": 30},
    )
    assert models.port() == models.DEFAULT_PORT
    assert models.lan_port() == models.DEFAULT_PORT + 1
    assert models.allowed_origins() == []
    assert models.idle_minutes() == models.DEFAULT_IDLE_MINUTES


def test_env_idle_minutes_beats_state(server, monkeypatch):
    server(state={"idle_minutes": 3})
    monkeypatch.setenv("SNOOZY_SERVER_IDLE_MINUTES", "0.5")
    assert models.idle_minutes() == 0.5


def test_sampling_placeholder():
    checkpoint = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
    assert models.sampling_placeholder("temperature", checkpoint) == "1.0 from the model"
    assert models.sampling_placeholder("top_p", checkpoint) == "0.95 from the model"
    assert models.sampling_placeholder("top_k", checkpoint) == "20 from the model"
    assert models.sampling_placeholder("top_k", {}) == "greedy"


def test_parse_sampling():
    assert models.parse_sampling("temperature", "  ") is None
    assert models.parse_sampling("temperature", "0.7") == 0.7
    assert models.parse_sampling("temperature", "0") == 0.0
    assert models.parse_sampling("top_p", "1") == 1.0
    assert models.parse_sampling("top_k", "40") == 40
    for field, text in (
        ("temperature", "2.5"),
        ("temperature", "-1"),
        ("temperature", "warm"),
        ("top_p", "0"),
        ("top_p", "1.1"),
        ("top_k", "2.5"),
        ("top_k", "1001"),
        ("temperature", "nan"),
    ):
        try:
            models.parse_sampling(field, text)
        except ValueError:
            continue
        raise AssertionError(f"{field}={text!r} should be rejected")


# --- server.json (#165) -------------------------------------------------------

import json  # noqa: E402

from snoozy_scribe.server import discovery  # noqa: E402


def test_discovery_writes_every_engine_pid():
    discovery.write("http://127.0.0.1:1", [11, 22])
    info = json.loads(discovery.DISCOVERY_PATH.read_text())
    assert info["engine_pid"] == 11 and info["engine_pids"] == [11, 22]
    assert info["version"] == 1
    discovery.write("http://127.0.0.1:1", [])
    info = json.loads(discovery.DISCOVERY_PATH.read_text())
    assert info["engine_pid"] is None and info["engine_pids"] == []
    discovery.remove()


def _stale(monkeypatch, info):
    discovery.DISCOVERY_PATH.parent.mkdir(parents=True, exist_ok=True)
    discovery.DISCOVERY_PATH.write_text(json.dumps({"version": 1, "url": "x", "pid": 999999999, **info}))
    killed = []
    monkeypatch.setattr(discovery, "kill_stale", killed.append)
    monkeypatch.setattr(discovery, "pid_alive", lambda pid: False)
    discovery.clear_stale()
    assert not discovery.DISCOVERY_PATH.exists()
    return killed


def test_clear_stale_kills_every_engine_pid(monkeypatch):
    assert _stale(monkeypatch, {"engine_pid": 11, "engine_pids": [11, 22]}) == [11, 22]


def test_clear_stale_falls_back_to_engine_pid(monkeypatch):
    assert _stale(monkeypatch, {"engine_pid": 11}) == [11]
    assert _stale(monkeypatch, {"engine_pid": None}) == []


# --- per-model unload migration (#219) ----------------------------------------


@pytest.fixture
def dictation_config(monkeypatch):
    """The effective config the migration reads, and no cached kinds."""
    from snoozy_scribe import model_library, settings_store
    from snoozy_scribe.model_library import UNKNOWN, Kind

    monkeypatch.setattr(model_library, "inspect_cached", lambda repo: Kind(None, refused=UNKNOWN))
    config = {}
    monkeypatch.setattr(settings_store, "effective_config_or_empty", lambda: config)
    return config


def test_migration_keeps_the_strongest_value(server, dictation_config):
    from snoozy_scribe.dictation.state import load_state
    from snoozy_scribe.local_llm import DEFAULT_DICTATION_CLEANUP_MODEL

    server(
        state={
            "models": {"chat": "org/llm", "stt": "org/whisper", "tts": "org/voice"},
            "role_idle_minutes": {"chat": 60, "stt": 5},
        },
        config={"role_idle_minutes": {"tts": "never", "chat": "pinned"}},
    )
    dictation_config["dictation"] = {"whisper_model": "org/whisper", "cleanup_model": "org/llm", "idle_minutes": 30,
                                     "cleanup_idle_minutes": "never"}
    models.migrate_model_idle()
    saved = models.server_state()
    # chat 60 (state wins over config's pinned) vs cleanup "never" (a pin) -> pinned
    assert saved["model_idle"] == {"org/llm": "pinned", "org/whisper": 30, "org/voice": "never"}
    assert "role_idle_minutes" not in saved
    assert load_state()["model_idle_migrated"] is True
    assert DEFAULT_DICTATION_CLEANUP_MODEL not in saved["model_idle"]


def test_migration_counts_the_old_dictation_default(server, dictation_config):
    from snoozy_scribe.local_llm import DEFAULT_DICTATION_CLEANUP_MODEL

    server(state={"models": {"stt": "org/whisper"}})
    dictation_config["dictation"] = {"whisper_model": "org/whisper"}
    models.migrate_model_idle()
    assert models.server_state()["model_idle"] == {"org/whisper": 15, DEFAULT_DICTATION_CLEANUP_MODEL: 15}


def test_migration_removes_the_settings_overrides_and_runs_once(server, dictation_config):
    from snoozy_scribe import settings_store
    from snoozy_scribe.dictation.state import STATE_PATH

    server(state={})
    removed = []
    real = settings_store.set_override

    def record(key, value, section=None):
        removed.append((section, key, value))
        real(key, value, section)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(settings_store, "set_override", record)
        models.migrate_model_idle()
        assert ("dictation", "idle_minutes", None) in removed
        assert ("dictation", "cleanup_idle_minutes", None) in removed
        first = STATE_PATH.read_text()
        models.update_server_state(lambda saved: saved.__setitem__("role_idle_minutes", {"chat": 5}))
        after = STATE_PATH.read_text()
        models.migrate_model_idle()
        assert STATE_PATH.read_text() == after != first


def test_old_keys_in_config_are_reported(server, caplog, monkeypatch):
    from snoozy_scribe import settings_store

    monkeypatch.setattr(settings_store, "base_config", lambda: {"dictation": {"idle_minutes": 15}, "server": {}})
    models.warn_ignored_idle_keys()
    assert "config.yaml dictation.idle_minutes is ignored" in caplog.text
    assert "role_idle_minutes" not in caplog.text
