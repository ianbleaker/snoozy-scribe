"""Engine model-load tracking: which requests load a model, and the
on_model_loading start/end pairing."""

import pytest

from snoozy_scribe.server.engine import Engine


@pytest.fixture
def engine():
    events = []
    eng = Engine(on_model_loading=lambda role, started: events.append((role, started)))
    eng.events = events
    return eng


def test_first_request_is_a_load(engine):
    assert engine.begin_model_load("chat", "repo/a") is True
    assert engine.events == [("chat", True)]
    engine.end_model_load("chat", "repo/a", ok=True)
    assert engine.events == [("chat", True), ("chat", False)]


def test_concurrent_same_repo_fires_once(engine):
    assert engine.begin_model_load("chat", "repo/a")
    assert engine.begin_model_load("chat", "repo/a")
    assert engine.events == [("chat", True)]
    engine.end_model_load("chat", "repo/a", ok=True)
    assert engine.events == [("chat", True)]
    engine.end_model_load("chat", "repo/a", ok=True)
    assert engine.events == [("chat", True), ("chat", False)]


def test_loaded_repo_is_not_a_load(engine):
    engine.begin_model_load("chat", "repo/a")
    engine.end_model_load("chat", "repo/a", ok=True)
    assert engine.begin_model_load("chat", "repo/a") is False
    assert engine.events == [("chat", True), ("chat", False)]


def test_other_repo_same_role_is_a_load(engine):
    engine.begin_model_load("chat", "repo/a")
    engine.end_model_load("chat", "repo/a", ok=True)
    assert engine.begin_model_load("chat", "repo/b") is True


def test_failed_load_stays_unloaded(engine):
    engine.begin_model_load("stt", "repo/a")
    engine.end_model_load("stt", "repo/a", ok=False)
    assert engine.events == [("stt", True), ("stt", False)]
    assert engine.begin_model_load("stt", "repo/a") is True


def test_stop_forgets_loaded(engine):
    engine.begin_model_load("tts", "repo/a")
    engine.end_model_load("tts", "repo/a", ok=True)
    engine.stop()
    assert engine.begin_model_load("tts", "repo/a") is True


def test_callback_errors_are_swallowed():
    def boom(role, started):
        raise RuntimeError("boom")

    eng = Engine(on_model_loading=boom)
    assert eng.begin_model_load("chat", "repo/a") is True
    eng.end_model_load("chat", "repo/a", ok=True)
    assert eng.begin_model_load("chat", "repo/a") is False


def test_two_repos_same_role_share_one_notice(engine):
    engine.begin_model_load("chat", "repo/a")
    engine.begin_model_load("chat", "repo/b")
    assert engine.events == [("chat", True)]
    engine.end_model_load("chat", "repo/a", ok=True)
    assert engine.events == [("chat", True)]
    engine.end_model_load("chat", "repo/b", ok=True)
    assert engine.events == [("chat", True), ("chat", False)]


def test_roles_are_independent(engine):
    engine.begin_model_load("chat", "repo/a")
    engine.begin_model_load("stt", "repo/s")
    engine.end_model_load("chat", "repo/a", ok=True)
    assert engine.events == [("chat", True), ("stt", True), ("chat", False)]
