"""models.dictation_models: which speech and cleanup repos dictation loads."""

from snoozy_scribe.local_llm import DEFAULT_DICTATION_CLEANUP_MODEL
from snoozy_scribe.models import dictation_models, dictation_speech_notice
from snoozy_scribe.server.models import default_model


def test_section_override_wins():
    config = {"whisper_model": "top/model", "dictation": {"whisper_model": "section/model"}}
    assert dictation_models(config)[0] == "section/model"


def test_top_level_whisper_model_is_ignored():
    """Transcription's own whisper_model isn't inherited by dictation (#204)."""
    assert dictation_models({"whisper_model": "top/model", "dictation": {}})[0] == default_model("stt")


def test_defaults_when_unset():
    assert dictation_models({}) == (default_model("stt"), DEFAULT_DICTATION_CLEANUP_MODEL)


def test_cleanup_off_gives_none():
    assert dictation_models({"dictation": {"cleanup": False, "cleanup_model": "x/y"}})[1] is None


def test_custom_cleanup_model():
    assert dictation_models({"dictation": {"cleanup_model": "custom/llm"}})[1] == "custom/llm"


def test_transcription_model_unset_is_stt_default():
    from snoozy_scribe.models import transcription_model

    assert transcription_model({}) == default_model("stt")
    assert transcription_model({"whisper_model": ""}) == default_model("stt")


def _cached_configs(monkeypatch, configs: dict, preprocessor: bool = True):
    """Fake cached config.json files (and preprocessor_config.json for all)."""
    from snoozy_scribe.server import models as server_models

    monkeypatch.setattr(
        server_models, "_cached_json", lambda repo, filename: configs.get(repo) if filename == "config.json" else None
    )
    monkeypatch.setattr(server_models, "_is_cached", lambda repo, filename: preprocessor and repo in configs)


def test_transcription_model_hf_layout_is_kept(monkeypatch):
    from snoozy_scribe.models import transcription_model

    _cached_configs(monkeypatch, {"org/whisper-asr": {"model_type": "whisper"}})
    assert transcription_model({"whisper_model": "org/whisper-asr"}) == "org/whisper-asr"
    # Not cached and not in the library: nothing tells, so it's kept.
    assert transcription_model({"whisper_model": "org/unknown"}) == "org/unknown"


def test_transcription_model_mlx_layout_falls_back(monkeypatch, caplog):
    """A stale value in the older MLX Whisper layout gives the default, never a mapped twin (#217)."""
    from snoozy_scribe.models import transcription_model

    _cached_configs(monkeypatch, {"mlx-community/whisper-large-v3-turbo": {"model_type": "whisper"}}, preprocessor=False)
    config = {"whisper_model": "mlx-community/whisper-large-v3-turbo"}
    assert transcription_model(config) == default_model("stt")
    assert "Older MLX Whisper layout" in caplog.text
    assert config == {"whisper_model": "mlx-community/whisper-large-v3-turbo"}


def test_transcription_model_non_whisper_falls_back(monkeypatch, caplog):
    """Transcription decodes with mlx-audio's Whisper: Parakeet or a text model gives the default."""
    from snoozy_scribe.models import transcription_model

    _cached_configs(monkeypatch, {"org/parakeet": {"model_type": "parakeet_tdt"}, "org/chat": {"model_type": "qwen3"}})
    assert transcription_model({"whisper_model": "org/parakeet"}) == default_model("stt")
    assert "Transcription needs a Whisper model" in caplog.text
    assert transcription_model({"whisper_model": "org/chat"}) == default_model("stt")


def test_dictation_models_fall_back_on_the_wrong_kind(monkeypatch, caplog):
    _cached_configs(
        monkeypatch,
        {"org/chat": {"model_type": "qwen3"}, "org/parakeet": {"model_type": "parakeet_tdt"}},
    )
    config = {"dictation": {"whisper_model": "org/chat", "cleanup_model": "org/parakeet"}}
    assert dictation_models(config) == (default_model("stt"), DEFAULT_DICTATION_CLEANUP_MODEL)
    assert "dictation.whisper_model org/chat can't be used" in caplog.text
    # Any speech model is fine for dictation, Whisper or not.
    assert dictation_models({"dictation": {"whisper_model": "org/parakeet"}})[0] == "org/parakeet"


def test_transcript_cleanup_model_unset_is_gemma_default():
    from snoozy_scribe.local_llm import DEFAULT_TRANSCRIPT_CLEANUP_MODEL
    from snoozy_scribe.models import transcript_cleanup_model

    assert DEFAULT_TRANSCRIPT_CLEANUP_MODEL == "mlx-community/gemma-4-e4b-it-4bit"
    assert transcript_cleanup_model({}) == DEFAULT_TRANSCRIPT_CLEANUP_MODEL
    assert transcript_cleanup_model({"transcript_cleanup": {"model": ""}}) == DEFAULT_TRANSCRIPT_CLEANUP_MODEL


def test_transcript_cleanup_model_set_text_repo_is_kept(monkeypatch):
    from snoozy_scribe.models import transcript_cleanup_model

    _cached_configs(monkeypatch, {"org/chat": {"model_type": "qwen3"}})
    assert transcript_cleanup_model({"transcript_cleanup": {"model": "org/chat"}}) == "org/chat"


def test_transcript_cleanup_model_speech_repo_falls_back(monkeypatch, caplog):
    from snoozy_scribe.local_llm import DEFAULT_TRANSCRIPT_CLEANUP_MODEL
    from snoozy_scribe.models import transcript_cleanup_model

    _cached_configs(monkeypatch, {"org/parakeet": {"model_type": "parakeet_tdt"}})
    config = {"transcript_cleanup": {"model": "org/parakeet"}}
    assert transcript_cleanup_model(config) == DEFAULT_TRANSCRIPT_CLEANUP_MODEL
    assert "transcript_cleanup.model org/parakeet can't be used" in caplog.text


# server.models sampling defaults (#172): the checkpoint's generation_config.json,
# the user's per-repo overrides on top.

import json  # noqa: E402

import huggingface_hub  # noqa: E402
import pytest  # noqa: E402

from snoozy_scribe.server import models as server_models  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_checkpoint_cache():
    server_models.checkpoint_sampling.cache_clear()
    yield
    server_models.checkpoint_sampling.cache_clear()


def _checkpoint(tmp_path, config) -> str:
    (tmp_path / "generation_config.json").write_text(json.dumps(config))
    return str(tmp_path)


def test_checkpoint_with_all_three_fields(tmp_path):
    repo = _checkpoint(tmp_path, {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "do_sample": True})
    assert server_models.checkpoint_sampling(repo) == {"temperature": 1.0, "top_p": 0.95, "top_k": 20}


def test_checkpoint_read_from_hub_cache_only(tmp_path, monkeypatch):
    path = tmp_path / "generation_config.json"
    path.write_text(json.dumps({"temperature": 0.7}))
    calls = []

    def fake(repo, filename, cache_dir=None):
        calls.append((repo, filename))
        return str(path)

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", fake)
    assert server_models.checkpoint_sampling("org/model") == {"temperature": 0.7}
    assert calls == [("org/model", "generation_config.json")]


def test_do_sample_false_skips_checkpoint_but_override_applies(tmp_path, server):
    repo = _checkpoint(tmp_path, {"do_sample": False, "temperature": 1.0})
    server(state={"sampling_overrides": {repo: {"temperature": 0.6}}})
    assert server_models.checkpoint_sampling(repo) == {}
    assert server_models.effective_sampling(repo) == {"temperature": 0.6}


def test_no_file(tmp_path, monkeypatch, server):
    server()
    assert server_models.checkpoint_sampling(str(tmp_path)) == {}
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: None)
    assert server_models.checkpoint_sampling("org/missing") == {}
    assert server_models.effective_sampling("org/missing") == {}


def test_unreadable_or_odd_files_give_nothing(tmp_path, monkeypatch):
    (tmp_path / "generation_config.json").write_text("not json")
    assert server_models.checkpoint_sampling(str(tmp_path)) == {}

    def boom(*_a, **_k):
        raise ValueError("bad repo id")

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", boom)
    assert server_models.checkpoint_sampling("not a repo!!") == {}


def test_non_numeric_and_bool_values_dropped(tmp_path):
    repo = _checkpoint(tmp_path, {"temperature": "0.7", "top_p": True, "top_k": 40})
    assert server_models.checkpoint_sampling(repo) == {"top_k": 40}


def test_local_directory_path_is_read(tmp_path):
    repo = _checkpoint(tmp_path, {"top_p": 0.8})
    assert server_models.checkpoint_sampling(repo) == {"top_p": 0.8}


def test_override_beats_checkpoint_for_one_field_only(tmp_path, server):
    repo = _checkpoint(tmp_path, {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
    server(state={"sampling_overrides": {repo: {"temperature": 0.7}}})
    assert server_models.effective_sampling(repo) == {"temperature": 0.7, "top_p": 0.95, "top_k": 20}


def test_out_of_range_override_dropped(server):
    server(state={"sampling_overrides": {"org/m": {"temperature": 3, "top_p": 0, "top_k": 2.5, "min_p": 0.1}}})
    assert server_models.sampling_overrides("org/m") == {}
    server(state={"sampling_overrides": {"org/m": {"temperature": 0, "top_p": 1, "top_k": 0}}})
    assert server_models.sampling_overrides("org/m") == {"temperature": 0.0, "top_p": 1.0, "top_k": 0}


def test_state_beats_config(server):
    server(
        state={"sampling_overrides": {"org/m": {"temperature": 0.6}}},
        config={"sampling_overrides": {"org/m": {"temperature": 0.9, "top_k": 10}, "org/n": {"top_k": 5}}},
    )
    assert server_models.sampling_overrides("org/m") == {"temperature": 0.6}
    assert server_models.sampling_overrides("org/n") == {"top_k": 5}


def test_set_and_clear_override(server):
    server(config={"sampling_overrides": {"org/m": {"top_k": 10}}})
    server_models.set_sampling_override("org/m", "temperature", 0.7)
    # The config's fields carry over into the new state entry.
    assert server_models.sampling_overrides("org/m") == {"top_k": 10, "temperature": 0.7}
    server_models.set_sampling_override("org/m", "temperature", None)
    assert server_models.sampling_overrides("org/m") == {"top_k": 10}
    with pytest.raises(ValueError):
        server_models.set_sampling_override("org/m", "top_p", 0)


def test_use_model_defaults_hides_config_overrides(server):
    server(config={"sampling_overrides": {"org/m": {"top_k": 10}}})
    server_models.set_sampling_override("org/m", "temperature", 0.7)
    server_models.clear_sampling_overrides("org/m")
    assert server_models.sampling_overrides("org/m") == {}


def test_model_idle_round_trips(server):
    server(state={"enabled": True})
    assert server_models.model_idle("org/a") is None
    server_models.set_model_idle("org/a", server_models.PINNED)
    server_models.set_model_idle("org/b", 30)
    assert server_models.server_state()["model_idle"] == {"org/a": "pinned", "org/b": 30}
    assert server_models.model_idle("org/a") == server_models.PINNED
    server_models.set_model_idle("org/a", None)
    server_models.set_model_idle("org/b", None)
    assert "model_idle" not in server_models.server_state()
    with pytest.raises(ValueError):
        server_models.set_model_idle("org/a", "Pinned")
    with pytest.raises(ValueError):
        server_models.set_model_idle("org/a", -1)


def test_model_idle_timeout(server, monkeypatch):
    server(state={"idle_minutes": 7, "model_idle": {"org/n": "never", "org/p": "pinned", "org/m": 30, "org/bad": "pin"}})
    assert server_models.model_idle_timeout("org/n") is None
    assert server_models.model_idle_timeout("org/p") is None
    assert server_models.model_idle_timeout("org/m") == 1800
    assert server_models.model_idle_timeout("org/bad") == 420
    assert server_models.model_idle_timeout("org/unset") == 420
    monkeypatch.setenv("SNOOZY_SERVER_IDLE_MINUTES", "1")
    assert server_models.model_idle_timeout("org/m") == 1800
    assert server_models.model_idle_timeout("org/unset") == 60


import pytest  # noqa: E402


def test_speech_notice_names_an_unusable_choice(monkeypatch):
    _cached_configs(
        monkeypatch,
        {"org/whisper-asr": {"model_type": "whisper"}, "mlx-community/whisper-large-v3-turbo": {"model_type": "whisper"}},
    )
    assert dictation_speech_notice({"dictation": {"whisper_model": "org/whisper-asr"}}) is None
    assert dictation_speech_notice({}) is None
    _cached_configs(monkeypatch, {"mlx-community/whisper-large-v3-turbo": {"model_type": "whisper"}}, preprocessor=False)
    assert dictation_speech_notice({"dictation": {"whisper_model": "mlx-community/whisper-large-v3-turbo"}}) == (
        "Speech model mlx-community/whisper-large-v3-turbo isn't available, so dictation uses the default; "
        "pick one in Settings › Dictation."
    )


# The old seeded cleanup repo in config.yaml counts as unset (#199).

OLD = "mlx-community/Qwen3-4B-Instruct-2507-4bit"


def _settings(monkeypatch, base: dict, saved: dict):
    from snoozy_scribe import settings_store

    monkeypatch.setattr(settings_store, "base_config", lambda: base)
    monkeypatch.setattr(settings_store, "overrides", lambda: saved)


def test_seeded_old_value_in_base_config_gives_default(monkeypatch, caplog):
    import logging

    from snoozy_scribe.local_llm import DEFAULT_TRANSCRIPT_CLEANUP_MODEL
    from snoozy_scribe.models import transcript_cleanup_model

    caplog.set_level(logging.INFO)
    config = {"transcript_cleanup": {"model": OLD}}
    _settings(monkeypatch, config, {})
    assert transcript_cleanup_model(config) == DEFAULT_TRANSCRIPT_CLEANUP_MODEL
    assert "from the seeded config" in caplog.text


def test_old_value_picked_in_settings_is_honoured(monkeypatch):
    from snoozy_scribe.models import transcript_cleanup_model

    _settings(monkeypatch, {"transcript_cleanup": {"model": OLD}}, {"transcript_cleanup": {"model": OLD}})
    assert transcript_cleanup_model({"transcript_cleanup": {"model": OLD}}) == OLD


def test_other_repo_in_base_config_is_kept(monkeypatch):
    from snoozy_scribe.models import transcript_cleanup_model

    config = {"transcript_cleanup": {"model": "org/other"}}
    _settings(monkeypatch, config, {})
    assert transcript_cleanup_model(config) == "org/other"


def test_old_value_in_another_config_file_is_honoured(monkeypatch):
    from snoozy_scribe.models import transcript_cleanup_model

    config = {"transcript_cleanup": {"model": OLD}}
    _settings(monkeypatch, config, {})
    assert transcript_cleanup_model(config, default_config=False) == OLD


def test_seeded_old_dictation_cleanup_gives_default(monkeypatch):
    config = {"dictation": {"cleanup_model": OLD}}
    _settings(monkeypatch, config, {})
    assert dictation_models(config)[1] == DEFAULT_DICTATION_CLEANUP_MODEL
    _settings(monkeypatch, config, {"dictation": {"cleanup_model": OLD}})
    assert dictation_models(config)[1] == OLD


def test_seeded_base_with_another_override_still_gives_default(monkeypatch):
    """Settings' "default" label reads the base config while an override is set."""
    from snoozy_scribe.local_llm import DEFAULT_TRANSCRIPT_CLEANUP_MODEL
    from snoozy_scribe.models import transcript_cleanup_model

    base = {"dictation": {"cleanup_model": OLD}, "transcript_cleanup": {"model": OLD}}
    saved = {"dictation": {"cleanup_model": "org/picked"}, "transcript_cleanup": {"model": "org/picked"}}
    _settings(monkeypatch, base, saved)
    assert dictation_models(base)[1] == DEFAULT_DICTATION_CLEANUP_MODEL
    assert transcript_cleanup_model(base) == DEFAULT_TRANSCRIPT_CLEANUP_MODEL
