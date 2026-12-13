"""The gateway's load window: load_role's rules, and the load ending on a
failed engine start."""

import pytest
from fastapi.testclient import TestClient

from snoozy_scribe.server import gateway, models
from snoozy_scribe.server.engine import Engine, EngineStartError
from snoozy_scribe.server.gateway import create_app, load_role

ASSIGNED = {"chat": "org/chat-model", "stt": "org/stt-model", "tts": "org/tts-model"}


@pytest.fixture
def assigned(monkeypatch):
    monkeypatch.setattr(models, "assigned", ASSIGNED.get)


def test_endpoint_role_wins(assigned):
    assert load_role("stt", "chat", "org/chat-model") == "stt"


def test_role_name_model(assigned):
    assert load_role(None, "tts", "org/tts-model") == "tts"


def test_assigned_repo(assigned):
    assert load_role(None, "org/chat-model", "org/chat-model") == "chat"


def test_unknown_repo_has_no_role(assigned):
    assert load_role(None, "org/other", "org/other") is None
    assert load_role(None, None, None) is None


class FailingEngine(Engine):
    def ensure_running(self, timeout: float = 120) -> str:
        raise EngineStartError("no engine")


def test_failed_start_ends_the_load(monkeypatch, assigned):
    monkeypatch.setattr(gateway, "resolve_model", lambda value, remote: (ASSIGNED.get(value, value), None))
    events = []
    engine = FailingEngine(on_model_loading=lambda role, started: events.append((role, started)))
    client = TestClient(create_app(engine, None), base_url="http://127.0.0.1")
    ends = []
    real_end = engine.end_model_load
    monkeypatch.setattr(engine, "end_model_load", lambda role, repo, ok: (ends.append(ok), real_end(role, repo, ok)))

    response = client.post("/v1/chat/completions", json={"model": "chat", "messages": []})

    assert response.status_code == 502
    assert events == [("chat", True), ("chat", False)]
    assert ends == [False]
    # Not marked loaded: the next request is a load again.
    assert engine.begin_model_load("chat", "org/chat-model") is True


def test_request_role_reaches_the_engine(monkeypatch, assigned):
    monkeypatch.setattr(gateway, "resolve_model", lambda value, remote: (ASSIGNED.get(value, value), None))
    engine = FailingEngine()
    roles = []
    monkeypatch.setattr(engine, "begin_request", lambda role=None: roles.append(("begin", role)))
    monkeypatch.setattr(engine, "end_request", lambda role=None: roles.append(("end", role)))
    client = TestClient(create_app(engine, None), base_url="http://127.0.0.1")

    client.post("/v1/chat/completions", json={"model": "chat", "messages": []})
    client.post("/v1/embeddings", json={"model": "org/other", "input": "x"})

    assert roles == [("begin", "chat"), ("end", "chat"), ("begin", None), ("end", None)]
