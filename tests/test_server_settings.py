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
