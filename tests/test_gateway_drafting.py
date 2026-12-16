"""Structured output to a drafting model gets a clear 400 (#193): mlx_vlm
refuses it while a drafter is loaded."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from conftest import FakePool
from snoozy_scribe.server import gateway, models
from snoozy_scribe.server.gateway import create_app, structured_output_requested


@pytest.mark.parametrize(
    "payload",
    [
        {"response_format": {"type": "json_schema", "json_schema": {"schema": {}}}},
        {"response_format": {"type": "json_object"}},
        {"text": {"format": {"type": "json_schema", "schema": {}}}},
        {"output_config": {"format": {"type": "json_schema", "schema": {}}}},
    ],
)
def test_structured_shapes(payload):
    assert structured_output_requested(payload) is True


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"response_format": {"type": "text"}},
        {"response_format": None},
        {"response_format": "json"},
        {"text": {"format": {"type": "text"}}},
        {"text": "plain"},
        {"text": {"format": "x"}},
        {"output_config": {"format": {"type": "text"}}},
        {"output_config": ["x"]},
    ],
)
def test_unstructured_or_malformed(payload):
    assert structured_output_requested(payload) is False


def _post(monkeypatch, drafter, path, body):
    monkeypatch.setattr(gateway, "resolve_model", lambda value, remote: ("org/chat-model", None))
    monkeypatch.setattr(models, "assigned", {"chat": "org/chat-model"}.get)
    monkeypatch.setattr(models, "effective_sampling", lambda repo: {})
    monkeypatch.setattr(models, "active_drafter", lambda repo: drafter)
    forwarded = []

    def engine_reply(request: httpx.Request) -> httpx.Response:
        forwarded.append(json.loads(request.content))
        return httpx.Response(200, stream=httpx.ByteStream(b"{}"))

    pool = FakePool()
    app = create_app(pool, None)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(engine_reply))
        response = client.post(path, json=body)
    return response, forwarded, pool


SCHEMA = {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}


def test_refused_while_drafting(monkeypatch):
    response, forwarded, pool = _post(
        monkeypatch, "org/drafter", "/v1/chat/completions", {"model": "chat", "messages": [], "response_format": SCHEMA}
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "structured_output_with_drafting"
    assert "org/chat-model" in response.json()["error"]["message"]
    assert forwarded == [] and pool.routed == []


def test_messages_path_refused_while_drafting(monkeypatch):
    body = {"model": "chat", "messages": [], "output_config": {"format": {"type": "json_schema", "schema": {}}}}
    response, forwarded, _pool = _post(monkeypatch, "org/drafter", "/v1/messages", body)
    assert response.status_code == 400 and forwarded == []


def test_proxied_without_a_drafter(monkeypatch):
    response, forwarded, _pool = _post(
        monkeypatch, None, "/v1/chat/completions", {"model": "chat", "messages": [], "response_format": SCHEMA}
    )
    assert response.status_code == 200
    assert forwarded[0]["response_format"] == SCHEMA


def test_plain_request_proxied_while_drafting(monkeypatch):
    response, forwarded, _pool = _post(monkeypatch, "org/drafter", "/v1/chat/completions", {"model": "chat", "messages": []})
    assert response.status_code == 200 and len(forwarded) == 1
