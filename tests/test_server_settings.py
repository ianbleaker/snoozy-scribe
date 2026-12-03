"""server/models.server_choice and update_server_state: state > config > default,
with the stricter config checks for security switches kept."""

import json

import pytest
import yaml

from snoozy_scribe import paths
from snoozy_scribe.dictation.state import STATE_PATH
from snoozy_scribe.server import models


@pytest.fixture
def server():
    """Write the `server` state and config sections; restores both files after."""
    config_path = paths.DEFAULT_CONFIG_PATH
    saved_config = config_path.read_text() if config_path.exists() else None
    saved_state = STATE_PATH.read_text() if STATE_PATH.exists() else None

    def write(state=None, config=None):
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATE_PATH.write_text(json.dumps({"server": state} if state is not None else {}))
        config_path.write_text(yaml.safe_dump({"server": config}) if config is not None else "{}\n")

    yield write
    if saved_config is None:
        config_path.unlink(missing_ok=True)
    else:
        config_path.write_text(saved_config)
    if saved_state is None:
        STATE_PATH.unlink(missing_ok=True)
    else:
        STATE_PATH.write_text(saved_state)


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
