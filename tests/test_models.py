"""models.dictation_models: which speech and cleanup repos dictation loads."""

from snoozy_scribe.local_llm import DEFAULT_CLEANUP_MODEL
from snoozy_scribe.models import DEFAULT_WHISPER_MODEL, WHISPER_CHOICES, dictation_models, dictation_speech_choices, dictation_speech_unavailable
from snoozy_scribe.server.models import default_model


def test_default_whisper_is_a_choice():
    assert DEFAULT_WHISPER_MODEL in [repo for _label, repo in WHISPER_CHOICES]


def test_section_override_wins():
    config = {"whisper_model": "top/model", "dictation": {"whisper_model": "section/model"}}
    assert dictation_models(config)[0] == "section/model"


def test_top_level_whisper_model_is_ignored():
    """Transcription's mlx-whisper repo isn't one the engine can load (#204)."""
    assert dictation_models({"whisper_model": "top/model", "dictation": {}})[0] == default_model("stt")


def test_defaults_when_unset():
    assert dictation_models({}) == (default_model("stt"), DEFAULT_CLEANUP_MODEL)


def test_speech_choices_are_model_servers_stt_list(monkeypatch):
    from types import SimpleNamespace

    from snoozy_scribe.server import models as server_models

    monkeypatch.setattr(server_models, "cached_repos", lambda: [SimpleNamespace(repo_id="org/a")])
    seen = []

    def role_choices(role, repos):
        seen.append((role, repos))
        return ["org/default", "org/a"]

    monkeypatch.setattr(server_models, "role_choices", role_choices)
    assert dictation_speech_choices() == ["org/default", "org/a"]
    assert seen == [("stt", ["org/a"])]


def test_cleanup_off_gives_none():
    assert dictation_models({"dictation": {"cleanup": False, "cleanup_model": "x/y"}})[1] is None


def test_custom_cleanup_model():
    assert dictation_models({"dictation": {"cleanup_model": "custom/llm"}})[1] == "custom/llm"


def test_transcription_model():
    from snoozy_scribe.models import transcription_model

    assert transcription_model({"whisper_model": "a/b"}) == "a/b"
    assert transcription_model({}) == DEFAULT_WHISPER_MODEL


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


def test_pinned_round_trips(server):
    server(config={"role_idle_minutes": {"chat": "pinned"}})
    assert server_models.role_idle_minutes("chat") == server_models.PINNED
    assert server_models.role_idle_timeout("chat") is None
    assert server_models.role_pinned("chat")
    assert not server_models.role_pinned("stt")
    server(state={"enabled": True})
    server_models.set_role_idle_minutes("stt", server_models.PINNED)
    assert server_models.server_state()["role_idle_minutes"] == {"stt": "pinned"}
    assert server_models.role_idle_minutes("stt") == server_models.PINNED
    assert server_models.role_idle_timeout("stt") is None


def test_pinned_needs_the_endpoint_on(server):
    server(state={"role_idle_minutes": {"chat": "pinned"}, "endpoints": {"chat": False}})
    assert not server_models.role_pinned("chat")
    assert server_models.role_idle_timeout("chat") is None


def test_other_strings_still_rejected(server, caplog):
    server(state={"idle_minutes": 7, "role_idle_minutes": {"chat": "pin"}})
    assert server_models.role_idle_timeout("chat") == 420
    assert not server_models.role_pinned("chat")
    assert "ignoring role_idle_minutes.chat 'pin'" in caplog.text
    with pytest.raises(ValueError):
        server_models.set_role_idle_minutes("chat", "Pinned")


# -- dictation idle settings (#196) ---------------------------------------

import pytest  # noqa: E402

from snoozy_scribe.config import DEFAULTS  # noqa: E402
from snoozy_scribe.models import dictation_idle_seconds  # noqa: E402


def test_idle_minutes_become_seconds():
    assert dictation_idle_seconds(15) == 900.0
    assert dictation_idle_seconds(1.5) == 90.0


def test_idle_never_is_none():
    assert dictation_idle_seconds("never") is None


@pytest.mark.parametrize("value", [0, -5, "15", "forever", None, True, float("inf")])
def test_idle_junk_is_the_default(value, caplog):
    assert dictation_idle_seconds(value, default_minutes=30) == 1800.0
    assert "isn't minutes" in caplog.text


def test_cleanup_idle_defaults_to_15_minutes():
    assert DEFAULTS["dictation"]["cleanup_idle_minutes"] == 15


def test_speech_model_outside_the_choices_is_unavailable(monkeypatch):
    import snoozy_scribe.models as local_models

    monkeypatch.setattr(local_models, "dictation_speech_choices", lambda: ["org/whisper-asr"])
    assert dictation_speech_unavailable("org/whisper-asr") is None
    assert dictation_speech_unavailable("mlx-community/whisper-large-v3-turbo") == (
        "Speech model mlx-community/whisper-large-v3-turbo isn't available; pick one in Settings › Dictation."
    )


# Speculative drafters (#193).

MODEL_12B = "mlx-community/gemma-4-12B-it-4bit"
DRAFTER_12B = "mlx-community/gemma-4-12B-it-assistant-4bit"


def _downloaded(monkeypatch, *repos):
    monkeypatch.setattr(server_models, "is_downloaded", lambda repo: repo in repos)


def test_drafting_on_by_default_for_a_listed_model(server, monkeypatch):
    server()
    _downloaded(monkeypatch, MODEL_12B, DRAFTER_12B)
    assert server_models.drafter_for(MODEL_12B) == DRAFTER_12B
    assert server_models.drafting_enabled(MODEL_12B) is True
    assert server_models.active_drafter(MODEL_12B) == DRAFTER_12B


def test_drafting_state_beats_config(server, monkeypatch):
    server(state={"drafting": {MODEL_12B: False}}, config={"drafting": {MODEL_12B: True}})
    _downloaded(monkeypatch, MODEL_12B, DRAFTER_12B)
    assert server_models.active_drafter(MODEL_12B) is None
    server(config={"drafting": {MODEL_12B: False}})
    assert server_models.active_drafter(MODEL_12B) is None


def test_set_drafting_enabled_round_trips(server):
    server()
    server_models.set_drafting_enabled(MODEL_12B, False)
    assert server_models.drafting_enabled(MODEL_12B) is False
    server_models.set_drafting_enabled(MODEL_12B, True)
    assert server_models.drafting_enabled(MODEL_12B) is True


def test_non_bool_drafting_value_is_ignored(server, caplog):
    server(config={"drafting": {MODEL_12B: "no"}})
    assert server_models.drafting_enabled(MODEL_12B) is True
    assert "drafting" in caplog.text


def test_unlisted_model_never_drafts(server, monkeypatch):
    server(state={"drafting": {"org/other": True}})
    _downloaded(monkeypatch, "org/other", DRAFTER_12B)
    assert server_models.active_drafter("org/other") is None


def test_drafter_not_downloaded_means_no_drafting(server, monkeypatch):
    server()
    _downloaded(monkeypatch, MODEL_12B)
    assert server_models.active_drafter(MODEL_12B) is None


def test_drafter_repos_are_not_role_choices(monkeypatch):
    monkeypatch.setattr(server_models, "guess_role", lambda repo: "chat")
    monkeypatch.setattr(server_models, "engine_cant_load", lambda repo: False)
    monkeypatch.setattr(server_models, "default_model", lambda role: "org/default")
    monkeypatch.setattr(server_models, "added", lambda role: [])
    assert server_models.role_choices("chat", [MODEL_12B, DRAFTER_12B]) == ["org/default", MODEL_12B]
