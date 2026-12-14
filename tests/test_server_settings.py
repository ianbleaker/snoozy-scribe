"""server/models.server_choice and update_server_state: state > config > default,
with the stricter config checks for security switches kept."""

from snoozy_scribe import paths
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


def test_role_idle_timeout_defaults_to_idle_minutes(server):
    server(state={"idle_minutes": 3})
    assert models.role_idle_timeout("chat") == 180


def test_role_idle_timeout_from_config(server):
    server(config={"role_idle_minutes": {"stt": 60}})
    assert models.role_idle_timeout("stt") == 3600
    assert models.role_idle_timeout("chat") == models.DEFAULT_IDLE_MINUTES * 60


def test_role_idle_state_overrides_config(server):
    server(state={"role_idle_minutes": {"chat": 5}}, config={"role_idle_minutes": {"chat": "never"}})
    assert models.role_idle_timeout("chat") == 300


def test_role_idle_never_is_none(server):
    server(config={"role_idle_minutes": {"chat": "never"}})
    assert models.role_idle_timeout("chat") is None


def test_role_idle_bad_values_fall_back(server):
    for bad in (-5, 0, "soon", True, None, [1]):
        server(state={"idle_minutes": 7, "role_idle_minutes": {"chat": bad}})
        assert models.role_idle_timeout("chat") == 420, bad


def test_env_idle_changes_only_the_default(server, monkeypatch):
    server(state={"role_idle_minutes": {"chat": 30}})
    monkeypatch.setenv("SNOOZY_SERVER_IDLE_MINUTES", "1")
    assert models.role_idle_timeout("chat") == 1800
    assert models.role_idle_timeout("stt") == 60


def test_set_role_idle_minutes(server):
    server(state={"enabled": True})
    models.set_role_idle_minutes("chat", "never")
    models.set_role_idle_minutes("stt", 60)
    assert models.server_state()["role_idle_minutes"] == {"chat": "never", "stt": 60}
    models.set_role_idle_minutes("chat", None)
    models.set_role_idle_minutes("stt", None)
    assert "role_idle_minutes" not in models.server_state()
    import pytest

    with pytest.raises(ValueError):
        models.set_role_idle_minutes("chat", -1)


def _checkpoint_files(monkeypatch, files: dict):
    """Fake the hub cache: {(repo, filename): json-able}."""
    import json

    import huggingface_hub

    def fake(repo, filename, cache_dir=None):
        if (repo, filename) not in files:
            return None
        path = paths.DATA_DIR / f"fake-{repo.replace('/', '-')}-{filename}"
        path.write_text(json.dumps(files[(repo, filename)]))
        return str(path)

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", fake)


def test_engine_cant_load_vlm_in_mlx_lm_layout(monkeypatch):
    vlm = {"model_type": "qwen4_moe", "vision_config": {}}
    _checkpoint_files(
        monkeypatch,
        {
            ("org/lm-layout", "config.json"): vlm,
            ("org/lm-layout", "model.safetensors.index.json"): {
                "weight_map": {"model.layers.0.w": "a", "lm_head.w": "a"}
            },
            ("org/vlm-layout", "config.json"): vlm,
            ("org/vlm-layout", "model.safetensors.index.json"): {
                "weight_map": {"language_model.model.layers.0.w": "a", "vision_tower.w": "a"}
            },
            ("org/text", "config.json"): {"model_type": "qwen3"},
            ("org/text", "model.safetensors.index.json"): {"weight_map": {"model.layers.0.w": "a"}},
            ("org/no-index", "config.json"): vlm,
        },
    )
    assert models.engine_cant_load("org/lm-layout") is True
    assert models.engine_cant_load("org/vlm-layout") is False
    assert models.engine_cant_load("org/text") is False
    assert models.engine_cant_load("org/no-index") is False
    assert models.engine_cant_load("org/uncached") is False
    monkeypatch.setattr(models, "guess_role", lambda repo: "chat")
    monkeypatch.setattr(models, "default_model", lambda role: "org/default")
    monkeypatch.setattr(models, "added", lambda role: [])
    assert models.role_choices("chat", ["org/lm-layout", "org/vlm-layout"]) == ["org/default", "org/vlm-layout"]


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


def test_engine_cant_load_mlx_whisper_layout(monkeypatch):
    whisper = {"model_type": "whisper"}
    _checkpoint_files(
        monkeypatch,
        {
            ("org/mlx-whisper", "config.json"): whisper,
            ("org/hf-whisper", "config.json"): whisper,
            ("org/hf-whisper", "preprocessor_config.json"): {"feature_size": 128},
            ("org/text", "config.json"): {"model_type": "qwen3"},
        },
    )
    assert models.engine_cant_load("org/mlx-whisper") is True
    assert models.engine_cant_load("org/hf-whisper") is False
    assert models.engine_cant_load("org/text") is False
    monkeypatch.setattr(models, "guess_role", lambda repo: "stt")
    monkeypatch.setattr(models, "default_model", lambda role: "org/default")
    monkeypatch.setattr(models, "added", lambda role: [])
    assert models.role_choices("stt", ["org/mlx-whisper", "org/hf-whisper"]) == ["org/default", "org/hf-whisper"]


def test_add_choice_appends_once_and_lists_it():
    models.add_choice("stt", "org/a")
    models.add_choice("stt", "org/b")
    models.add_choice("stt", "org/a")
    assert models.added("stt") == ["org/b", "org/a"]
    assert models.added("chat") == []
