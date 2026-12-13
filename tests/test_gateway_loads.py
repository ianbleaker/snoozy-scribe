"""The gateway on the engine pool (#165): load_role's rules, routing by
model, the model checks before any engine starts, the pool's refusals, and
the lease released on every exit."""

import asyncio
import json
import threading

import httpx
import pytest
from fastapi.testclient import TestClient

from snoozy_scribe.server import gateway, models
from snoozy_scribe.server.engine import EngineStartError
from snoozy_scribe.server.gateway import create_app, load_role
from snoozy_scribe.server.pool import CLIENT, MemoryBusy, MemoryNever, QueueFull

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


@pytest.fixture
def resolved(monkeypatch, assigned):
    monkeypatch.setattr(gateway, "resolve_model", lambda value, remote: (ASSIGNED.get(value, value), None))


def make_client(pool, reply=None):
    app = create_app(pool, None)
    client = TestClient(app, base_url="http://127.0.0.1")
    client.__enter__()
    if reply is not None:
        app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
    return client


def code(response):
    return response.json()["error"]["code"]


def ok_reply(request):
    return httpx.Response(200, headers={"content-type": "application/json"}, stream=httpx.ByteStream(b"{}"))


def test_request_routes_by_model_and_role(fake_pool, resolved):
    client = make_client(fake_pool, ok_reply)
    client.post("/v1/chat/completions", json={"model": "chat", "messages": []})
    client.post("/v1/embeddings", json={"model": "org/other", "input": "x"})
    assert fake_pool.routed == [("org/chat-model", "chat", CLIENT), ("org/other", None, CLIENT)]


def test_role_endpoint_without_model_uses_the_role(fake_pool, resolved):
    sent = []

    def reply(request):
        sent.append(json.loads(request.content))
        return ok_reply(request)

    client = make_client(fake_pool, reply)
    assert client.post("/v1/chat/completions", json={"messages": []}).status_code == 200
    assert fake_pool.routed == [("org/chat-model", "chat", CLIENT)]
    assert sent[0]["model"] == "org/chat-model"


def test_other_path_without_model_is_400(fake_pool, resolved):
    client = make_client(fake_pool)
    response = client.post("/v1/embeddings", json={"input": "x"})
    assert response.status_code == 400 and code(response) == "model_required"
    response = client.get("/v1/responses/abc")
    assert response.status_code == 400 and code(response) == "model_required"
    assert fake_pool.routed == []


def test_unknown_bare_name_is_404_and_spawns_nothing(fake_pool, monkeypatch):
    monkeypatch.setattr(models, "is_downloaded", lambda repo: False)
    monkeypatch.setattr(models, "is_downloading", lambda repo: False)
    client = make_client(fake_pool)
    response = client.post("/v1/embeddings", json={"model": "junk", "input": "x"})
    assert response.status_code == 404 and code(response) == "model_not_found"
    assert fake_pool.routed == []


def test_downloaded_bare_name_passes(fake_pool, monkeypatch):
    monkeypatch.setattr(models, "is_downloaded", lambda repo: repo == "local-model")
    monkeypatch.setattr(models, "is_downloading", lambda repo: False)
    client = make_client(fake_pool, ok_reply)
    assert client.post("/v1/embeddings", json={"model": "local-model", "input": "x"}).status_code == 200
    assert fake_pool.routed == [("local-model", None, CLIENT)]


def test_queue_full_is_429_with_retry_after(fake_pool, resolved):
    fake_pool.route_error = QueueFull("org/chat-model")
    response = make_client(fake_pool).post("/v1/chat/completions", json={"model": "chat", "messages": []})
    assert response.status_code == 429 and code(response) == "queue_full"
    assert response.headers["retry-after"] == "5"


def test_memory_busy_is_503_and_never_is_507(fake_pool, resolved, monkeypatch):
    monkeypatch.setattr(models, "MEMORY_LIMIT", 0.75)
    client = make_client(fake_pool)
    fake_pool.route_error = MemoryBusy("org/chat-model", ["org/other"])
    response = client.post("/v1/chat/completions", json={"model": "chat", "messages": []})
    assert response.status_code == 503 and code(response) == "memory_busy"
    assert response.headers["retry-after"] == "10"
    assert "org/other" in response.json()["error"]["message"]
    fake_pool.route_error = MemoryNever("org/chat-model", 40 * 1024**3, 48 * 1024**3, ["org/pinned"])
    response = client.post("/v1/chat/completions", json={"model": "chat", "messages": []})
    assert response.status_code == 507 and code(response) == "memory_guard"
    assert "retry-after" not in response.headers
    assert "org/pinned" in response.json()["error"]["message"]


def test_failed_start_is_502_and_releases_nothing(fake_pool, resolved):
    fake_pool.start_error = EngineStartError("no engine")
    response = make_client(fake_pool).post("/v1/chat/completions", json={"model": "chat", "messages": []})
    assert response.status_code == 502 and code(response) == "engine_start_failed"
    assert fake_pool.leases == []


def test_lease_released_after_the_stream_ends(fake_pool, resolved):
    client = make_client(fake_pool, ok_reply)
    assert client.post("/v1/chat/completions", json={"model": "chat", "messages": []}).status_code == 200
    (lease,) = fake_pool.leases
    assert lease.loads == [True] and lease.released == 1


def test_error_answer_marks_the_load_failed(fake_pool, resolved):
    def reply(request):
        return httpx.Response(404, stream=httpx.ByteStream(b"{}"))

    make_client(fake_pool, reply).post("/v1/chat/completions", json={"model": "chat", "messages": []})
    (lease,) = fake_pool.leases
    assert lease.loads == [False] and lease.released == 1


def test_lease_released_when_the_engine_does_not_answer(fake_pool, resolved):
    def reply(request):
        raise httpx.ConnectError("refused")

    response = make_client(fake_pool, reply).post("/v1/chat/completions", json={"model": "chat", "messages": []})
    assert response.status_code == 502
    assert fake_pool.leases[0].released == 1


async def _call(app, receive):
    """Run one POST through the ASGI app; returns the messages it sent."""
    sent = []

    async def send(message):
        sent.append(message)

    body = json.dumps({"model": "chat", "messages": [], "stream": True}).encode()
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
        "scheme": "http", "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions",
        "query_string": b"", "root_path": "", "server": ("127.0.0.1", 8000), "client": ("127.0.0.1", 5000),
        "headers": [(b"host", b"127.0.0.1"), (b"content-type", b"application/json")],
    }  # fmt: skip
    await app(scope, receive(body), send)
    return sent


def test_disconnect_while_waiting_cancels_the_pending(fake_pool, resolved):
    waiting, release = threading.Event(), threading.Event()
    fake_pool.wait_hook = lambda pending: (waiting.set(), release.wait(5))
    app = create_app(fake_pool, None)

    def receive(body):
        async def inner():
            return {"type": "http.request", "body": body, "more_body": False}

        return inner

    async def run():
        task = asyncio.ensure_future(_call(app, receive))
        while not waiting.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()

    asyncio.run(run())
    assert fake_pool.pendings[0].cancelled == 1


def test_disconnect_mid_stream_releases_the_lease(fake_pool, resolved):
    disconnected = asyncio.Event()

    class Endless(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"data: {}\n\n"
            await asyncio.sleep(10)

        async def aclose(self):
            pass

    app = create_app(fake_pool, None)
    app.state.client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Endless())
        )
    )

    def receive(body):
        calls = []

        async def inner():
            calls.append(1)
            if len(calls) == 1:
                return {"type": "http.request", "body": body, "more_body": False}
            await disconnected.wait()
            return {"type": "http.disconnect"}

        return inner

    async def run():
        task = asyncio.ensure_future(_call(app, receive))
        while not fake_pool.leases:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        disconnected.set()
        await asyncio.wait_for(task, 5)

    asyncio.run(run())
    assert fake_pool.leases[0].released == 1
