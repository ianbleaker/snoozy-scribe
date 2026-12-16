"""The engine child's drafter (#193): set per model, never inherited."""

from snoozy_scribe.server import engine, models


def test_listed_model_with_drafter_gets_it(monkeypatch):
    monkeypatch.setattr(models, "active_drafter", lambda repo: "org/drafter" if repo == "org/target" else None)
    env = engine.engine_env("org/target", 2)
    assert env["MLX_VLM_DRAFT_MODEL"] == "org/drafter"
    assert "MLX_VLM_DRAFT_KIND" not in env
    assert env["MLX_VLM_MAX_NUM_SEQS"] == "2"


def test_inherited_draft_variables_are_dropped(monkeypatch):
    monkeypatch.setenv("MLX_VLM_DRAFT_MODEL", "org/from-shell")
    monkeypatch.setenv("MLX_VLM_DRAFT_KIND", "dflash")
    monkeypatch.setattr(models, "active_drafter", lambda repo: None)
    env = engine.engine_env("org/whisper", 2)
    assert not any(name.startswith("MLX_VLM_DRAFT_") for name in env)
    assert env["HF_HUB_OFFLINE"] == "1"
