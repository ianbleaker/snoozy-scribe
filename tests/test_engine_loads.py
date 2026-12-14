"""Engine model-load tracking for its one model: which requests load it,
the on_model_loading start/end pairing, and the busy/idle signals."""

import pytest

from snoozy_scribe.server.engine import Engine


@pytest.fixture
def engine():
    events = []
    eng = Engine("repo/a", on_model_loading=lambda role, started: events.append((role, started)))
    eng.events = events
    return eng


def test_first_request_is_a_load(engine):
    assert engine.begin_model_load("chat") is True
    assert engine.events == [("chat", True)]
    engine.end_model_load("chat", ok=True)
    assert engine.events == [("chat", True), ("chat", False)]
    assert engine.loaded


def test_concurrent_loads_fire_once(engine):
    assert engine.begin_model_load("chat")
    assert engine.begin_model_load("chat")
    assert engine.events == [("chat", True)]
    engine.end_model_load("chat", ok=True)
    assert engine.events == [("chat", True)]
    engine.end_model_load("chat", ok=True)
    assert engine.events == [("chat", True), ("chat", False)]


def test_loaded_model_is_not_a_load(engine):
    engine.begin_model_load("chat")
    engine.end_model_load("chat", ok=True)
    assert engine.begin_model_load("chat") is False
    assert engine.begin_model_load("stt") is False
    assert engine.events == [("chat", True), ("chat", False)]


def test_failed_load_stays_unloaded(engine):
    engine.begin_model_load("stt")
    engine.end_model_load("stt", ok=False)
    assert engine.events == [("stt", True), ("stt", False)]
    assert not engine.loaded
    assert engine.begin_model_load("stt") is True


def test_stop_forgets_loaded(engine):
    engine.begin_model_load("tts")
    engine.end_model_load("tts", ok=True)
    engine.stop()
    assert engine.begin_model_load("tts") is True


def test_callback_errors_are_swallowed():
    def boom(role, started):
        raise RuntimeError("boom")

    eng = Engine("repo/a", on_model_loading=boom)
    assert eng.begin_model_load("chat") is True
    eng.end_model_load("chat", ok=True)
    assert eng.begin_model_load("chat") is False


def test_roles_are_independent(engine):
    engine.begin_model_load("chat")
    engine.begin_model_load("stt")
    engine.end_model_load("chat", ok=True)
    assert engine.events == [("chat", True), ("stt", True), ("chat", False)]


def test_busy_while_requests_or_loads(engine):
    assert not engine.busy
    engine.begin_request()
    assert engine.busy
    engine.end_request()
    assert not engine.busy
    engine.begin_model_load("chat")
    assert engine.busy and engine.loading
    engine.end_model_load("chat", ok=False)
    assert not engine.busy


def test_last_used_moves_with_requests(engine):
    before = engine.last_used
    engine.begin_request()
    engine.end_request()
    assert engine.last_used >= before


def test_footprint_none_while_stopped(engine):
    assert engine.footprint() is None


def test_warm_loads_with_one_request(engine, monkeypatch):
    sent = []
    monkeypatch.setattr(engine, "ensure_running", lambda: "http://engine.test")
    monkeypatch.setattr(engine, "_send_warmup", lambda base, request: sent.append(request) or True)
    assert engine.warm("chat") is True
    assert [r["json"]["model"] for r in sent] == ["repo/a"]
    assert engine.loaded and engine.events == [("chat", True), ("chat", False)]
    assert engine.warm("chat") is True
    assert len(sent) == 1


def test_dictation_stt_owner_warms_like_stt():
    from snoozy_scribe.server.engine import warmup_request
    from snoozy_scribe.server.pool import SCRIBE_STT

    assert warmup_request(SCRIBE_STT, "repo/w", []) == warmup_request("stt", "repo/w", [])
