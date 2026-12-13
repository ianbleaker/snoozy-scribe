"""The gateway's sampling defaults (#172): filled into chat requests that send
none, never over a client's own."""

import json

import httpx
from fastapi.testclient import TestClient

from snoozy_scribe.server import gateway, models
from snoozy_scribe.server.engine import Engine
from snoozy_scribe.server.gateway import apply_sampling_defaults, apply_seed, create_app

DEFAULTS = {"temperature": 0.7, "top_p": 0.95, "top_k": 20}


def test_filled_when_none_set():
    payload = {"model": "m", "messages": []}
    assert apply_sampling_defaults("chat/completions", payload, DEFAULTS) is True
    assert payload == {"model": "m", "messages": [], **DEFAULTS}
    payload = {"model": "m", "prompt": "x"}
    assert apply_sampling_defaults("/completions", payload, DEFAULTS) is True


def test_untouched_when_client_sets_one():
    for sent in ({"temperature": 1.2}, {"top_k": 5}):
        payload = {"model": "m", **sent}
        assert apply_sampling_defaults("chat/completions", payload, DEFAULTS) is False
        assert payload == {"model": "m", **sent}


def test_untouched_for_responses():
    payload = {"model": "m", "input": "x"}
    assert apply_sampling_defaults("responses", payload, DEFAULTS) is False
    assert payload == {"model": "m", "input": "x"}


def test_untouched_without_defaults():
    payload = {"model": "m"}
    assert apply_sampling_defaults("chat/completions", payload, {}) is False
    assert payload == {"model": "m"}


class StubEngine(Engine):
    def ensure_running(self, timeout: float = 120) -> str:
        return "http://engine.test"


def test_forwarded_body_carries_the_defaults(monkeypatch):
    monkeypatch.setattr(gateway, "resolve_model", lambda value, remote: ("org/chat-model", None))
    monkeypatch.setattr(models, "assigned", {"chat": "org/chat-model"}.get)
    monkeypatch.setattr(models, "effective_sampling", lambda repo: DEFAULTS if repo == "org/chat-model" else {})
    forwarded = []

    def engine_reply(request: httpx.Request) -> httpx.Response:
        forwarded.append(json.loads(request.content))
        return httpx.Response(200, stream=httpx.ByteStream(b"{}"))

    app = create_app(StubEngine(), None)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(engine_reply))
        response = client.post("/v1/chat/completions", json={"model": "chat", "messages": []})
        assert response.status_code == 200
        client.post("/v1/chat/completions", json={"model": "chat", "messages": [], "temperature": 0})

    seeds = [body.pop("seed") for body in forwarded]
    assert all(isinstance(seed, int) for seed in seeds)
    assert forwarded[0] == {"model": "org/chat-model", "messages": [], **DEFAULTS}
    assert forwarded[1] == {"model": "org/chat-model", "messages": [], "temperature": 0}


def test_seed_added_only_when_missing():
    payload = {"model": "m"}
    assert apply_seed("chat/completions", payload) is True
    assert 0 <= payload["seed"] < 2**31
    sent = {"model": "m", "seed": 7}
    assert apply_seed("completions", sent) is False and sent["seed"] == 7
    other = {"model": "m"}
    assert apply_seed("responses", other) is False and "seed" not in other
