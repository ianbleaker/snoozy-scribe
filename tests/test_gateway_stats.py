"""Serving stats in the gateway (#168): what each proxied request records,
the usage event the gateway asks for and hides, and GET /scribe/v1/stats."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from snoozy_scribe.server import gateway, models, stats
from conftest import FakePool
from snoozy_scribe.server.gateway import create_app
from snoozy_scribe.server.stats import StatsStore

REPO = "org/chat-model"
USAGE = {"prompt_tokens": 25, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 4}}
TIMINGS = {"prompt_per_second": 65.0, "predicted_per_second": 42.0, "peak_memory": 32.7}


def sse(obj) -> bytes:
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


ROLE = {"choices": [{"delta": {"role": "assistant", "content": ""}}], "usage": None}
TEXT = {"choices": [{"delta": {"content": "Hi"}}], "usage": None}
USAGE_EVENT = {"choices": [], "usage": USAGE, "timings": TIMINGS}
STREAM = sse(ROLE) + sse(TEXT) + sse(USAGE_EVENT) + b"data: [DONE]\n\n"


@pytest.fixture
def store(tmp_path, monkeypatch):
    store = StatsStore(tmp_path / "requests.jsonl")
    monkeypatch.setattr(stats, "store", lambda: store)
    return store


@pytest.fixture
def gateway_client(monkeypatch, store):
    """A TestClient whose engine answers with `reply(request)`; forwarded
    requests land in `sent`."""
    monkeypatch.setattr(gateway, "resolve_model", lambda value, remote: (REPO if value == "chat" else value, None))
    monkeypatch.setattr(models, "assigned", {"chat": REPO}.get)
    monkeypatch.setattr(models, "effective_sampling", lambda repo: {})
    sent, opened = [], []

    def make(reply):
        def handler(request: httpx.Request) -> httpx.Response:
            sent.append(request)
            return reply(request)

        app = create_app(FakePool(), None)
        client = TestClient(app, base_url="http://127.0.0.1")
        client.__enter__()
        opened.append(client)
        app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return client

    yield make, sent
    for client in opened:
        client.__exit__(None, None, None)


def raw(status: int, body, content_type: str = "application/json") -> httpx.Response:
    """A reply the gateway can relay raw (httpx's json=/content= ones are pre-read)."""
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    return httpx.Response(status, headers={"content-type": content_type}, stream=httpx.ByteStream(data))


def stream_reply(request):
    return raw(200, STREAM, "text/event-stream")


def test_streamed_chat_without_include_usage(gateway_client, store):
    make, sent = gateway_client
    client = make(stream_reply)
    response = client.post("/v1/chat/completions", json={"model": "chat", "messages": [], "stream": True})
    assert response.status_code == 200
    assert response.content == sse(ROLE) + sse(TEXT) + b"data: [DONE]\n\n"
    assert json.loads(sent[0].content)["stream_options"] == {"include_usage": True}
    [record] = store.load()
    assert record["client"] == "testclient"
    assert record["role"] == "chat" and record["model"] == REPO and record["endpoint"] == "chat/completions"
    assert (record["prompt_tokens"], record["cached_tokens"], record["completion_tokens"]) == (25, 4, 3)
    assert (record["prefill_tok_s"], record["decode_tok_s"], record["peak_memory_gb"]) == (65.0, 42.0, 32.7)
    assert record["ttft_s"] is not None and record["status"] == 200 and record["remote"] is True


def test_streamed_chat_with_include_usage_keeps_the_event(gateway_client, store):
    make, sent = gateway_client
    client = make(stream_reply)
    body = {"model": "chat", "messages": [], "stream": True, "stream_options": {"include_usage": True}}
    response = client.post("/v1/chat/completions", json=body)
    assert response.content == STREAM
    assert store.load()[0]["completion_tokens"] == 3


def test_non_streamed_chat(gateway_client, store):
    make, _sent = gateway_client
    reply = {"choices": [{"message": {"content": "Hi"}}], "usage": USAGE, "timings": TIMINGS}
    client = make(lambda request: raw(200, reply))
    response = client.post("/v1/chat/completions", json={"model": "chat", "messages": []})
    assert response.json() == reply
    [record] = store.load()
    assert record["prompt_tokens"] == 25 and record["decode_tok_s"] == 42.0 and record["ttft_s"] is None


def test_client_header_honoured_and_not_forwarded(gateway_client, store):
    make, sent = gateway_client
    client = make(stream_reply)
    client.post(
        "/v1/chat/completions",
        json={"model": "chat", "messages": [], "stream": True},
        headers={"X-Scribe-Client": "Wordsmith"},
    )
    assert store.load()[0]["client"] == "Wordsmith"
    assert "x-scribe-client" not in sent[0].headers


def test_upstream_500_recorded_with_null_tokens(gateway_client, store):
    make, _sent = gateway_client
    client = make(lambda request: raw(500, {"error": "boom"}))
    response = client.post("/v1/chat/completions", json={"model": "chat", "messages": []})
    assert response.status_code == 500
    [record] = store.load()
    assert record["status"] == 500 and record["prompt_tokens"] is None and record["completion_tokens"] is None


def test_disabled_endpoint_not_recorded(gateway_client, store, monkeypatch):
    make, sent = gateway_client
    client = make(stream_reply)
    monkeypatch.setattr(models, "endpoint_enabled", lambda name: name != "chat")
    response = client.post("/v1/chat/completions", json={"model": "chat", "messages": []})
    assert response.status_code == 403 and response.json()["error"]["code"] == "endpoint_disabled"
    assert store.load() == [] and sent == []


def test_speech_records_input_chars(gateway_client, store):
    make, _sent = gateway_client
    client = make(lambda request: raw(200, b"RIFF", "audio/wav"))
    client.post("/v1/audio/speech", json={"model": "tts", "input": "Hallo Welt"})
    [record] = store.load()
    assert record["role"] == "tts" and record["input_chars"] == 10


def test_transcription_records_audio_seconds(gateway_client, store):
    from snoozy_scribe.server.engine import silent_wav

    make, _sent = gateway_client
    client = make(lambda request: raw(200, {"text": ""}))
    clip = {"file": ("a.wav", silent_wav(1.0), "audio/wav")}
    client.post("/v1/audio/transcriptions", data={"model": "stt"}, files=clip)
    [record] = store.load()
    assert record["role"] == "stt" and abs(record["audio_s"] - 1.0) < 0.01


def test_verbose_json_transcription_gets_duration(gateway_client, store):
    from snoozy_scribe.server.engine import silent_wav

    make, _sent = gateway_client
    clip = {"file": ("a.wav", silent_wav(1.0), "audio/wav")}
    verbose = {"model": "stt", "response_format": "verbose_json"}
    reply = {"text": "hi", "language": "en", "segments": [{"start": 0.0, "end": 1.0, "text": "hi"}]}
    body = make(lambda request: raw(200, reply)).post("/v1/audio/transcriptions", data=verbose, files=clip).json()
    assert abs(body.pop("duration") - 1.0) < 0.01 and body == reply

    # The engine's own duration wins; plain json replies are left alone.
    own = make(lambda request: raw(200, {**reply, "duration": 7.5}))
    assert own.post("/v1/audio/transcriptions", data=verbose, files=clip).json()["duration"] == 7.5
    plain = make(lambda request: raw(200, {"text": "hi"}))
    assert plain.post("/v1/audio/transcriptions", data={"model": "stt"}, files=clip).json() == {"text": "hi"}


def test_other_paths_not_recorded(gateway_client, store):
    make, _sent = gateway_client
    client = make(lambda request: raw(200, {"data": []}))
    client.post("/v1/embeddings", json={"model": "org/x", "input": "x"})
    assert store.load() == []


# --- GET /scribe/v1/stats ----------------------------------------------------


@pytest.fixture
def stats_client(store):
    old = {"ts": stats.SESSION_START - 100, "client": "old", "role": "chat", "model": "m1", "status": 200}
    store.append(old)
    store.append({"ts": stats.SESSION_START + 1, "client": "Wordsmith", "role": "chat", "model": "m1", "status": 200,
                  "prompt_tokens": 100, "cached_tokens": 50, "decode_tok_s": 40.0})  # fmt: skip
    store.append({"ts": stats.SESSION_START + 2, "client": "Wordsmith", "role": "stt", "model": "w", "status": 500,
                  "elapsed_s": 1.0, "audio_s": 4.0})  # fmt: skip
    store.append({"ts": stats.SESSION_START + 3, "client": "agent", "role": "chat", "model": "m2", "status": 200})
    with TestClient(create_app(FakePool(), None), base_url="http://127.0.0.1") as client:
        yield client


def test_stats_shape(stats_client):
    body = stats_client.get("/scribe/v1/stats", params={"period": "all"}).json()
    keys = {"period", "session_start", "summary", "by_client", "by_role", "by_model", "clients", "roles", "models"}
    assert set(body) == keys
    assert body["period"] == "all" and body["session_start"] == stats.SESSION_START
    assert body["summary"]["requests"] == 4 and body["summary"]["errors"] == 1
    top = body["by_client"][0]
    assert top["name"] == "Wordsmith" and top["requests"] == 2
    assert body["clients"] == ["Wordsmith", "agent", "old"]
    assert body["roles"] == ["chat", "stt"] and body["models"] == ["m1", "m2", "w"]


def test_stats_session_excludes_older_records(stats_client):
    body = stats_client.get("/scribe/v1/stats").json()
    assert body["period"] == "session" and body["summary"]["requests"] == 3
    assert "old" not in body["clients"]


def test_stats_filters(stats_client):
    body = stats_client.get("/scribe/v1/stats", params={"client": "Wordsmith", "role": "chat"}).json()
    summary = body["summary"]
    assert summary["requests"] == 1 and summary["cache_efficiency"] == 0.5 and summary["avg_decode_tok_s"] == 40.0
    assert [row["name"] for row in body["by_model"]] == ["m1"]
    assert stats_client.get("/scribe/v1/stats", params={"model": "w"}).json()["summary"]["avg_rtf"] == 0.25


def test_stats_bad_period(stats_client):
    response = stats_client.get("/scribe/v1/stats", params={"period": "week"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"
