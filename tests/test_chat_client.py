"""chat_client (#179, #235): the Chat window's requests, streaming from a
pool engine, stream parsing, errors, stats line and model list."""

import json

import httpx
import pytest

from snoozy_scribe import chat_client
from snoozy_scribe.chat_client import (
    ChatStream,
    Event,
    StreamParser,
    build_request,
    error_message,
    format_stats,
    model_choices,
)
from snoozy_scribe.server import models, stats
from snoozy_scribe.server.pool import SCRIBE, SCRIBE_CHAT, MemoryNever, PoolError

HISTORY = [
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello!", "reasoning": "The user greets me.", "stats": "x"},
    {"role": "user", "content": "How are you?"},
]


def test_effort_off_sends_no_budget():
    body = build_request(HISTORY, "", "chat", "off")
    assert body["reasoning_effort"] == "off" and "thinking_budget" not in body


def test_low_and_high_send_the_budget():
    for effort in ("low", "high"):
        body = build_request(HISTORY, "", "chat", effort)
        assert body["reasoning_effort"] == effort and body["thinking_budget"] == 5000


def test_stream_with_usage():
    body = build_request(HISTORY, "", "org/m", "low")
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    assert body["model"] == "org/m" and body["max_tokens"] == chat_client.MAX_TOKENS


def test_system_prompt_only_when_not_blank():
    assert build_request(HISTORY, "  \n ", "chat", "low")["messages"][0]["role"] == "user"
    messages = build_request(HISTORY, " Be brief. ", "chat", "low")["messages"]
    assert messages[0] == {"role": "system", "content": "Be brief."}


def test_history_carries_content_only():
    messages = build_request(HISTORY, "", "chat", "low")["messages"]
    assert messages == [{"role": t["role"], "content": t["content"]} for t in HISTORY]


def test_no_sampling_fields():
    body = build_request(HISTORY, "sys", "chat", "high")
    assert not {"temperature", "top_p", "top_k", "seed"} & set(body)


def test_engine_body_fills_sampling_and_a_seed(monkeypatch):
    from snoozy_scribe.server import models

    monkeypatch.setattr(models, "effective_sampling", lambda repo: {"temperature": 0.7})
    body = build_request(HISTORY, "", "org/m", "low")
    before = json.dumps(body)
    sent = chat_client.engine_body(body)
    assert sent["temperature"] == 0.7 and isinstance(sent["seed"], int)
    assert json.dumps(body) == before


def sse(obj) -> bytes:
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def delta(**fields):
    nulls = {"content": None, "reasoning_content": None, "reasoning": None}
    return {"choices": [{"delta": {**nulls, **fields}}], "usage": None}


def test_parser_split_events_and_reasoning_names():
    stream = (
        sse(delta(role="assistant", content=""))
        + sse(delta(reasoning_content="Think", reasoning="Think"))
        + sse(delta(reasoning=" more"))
        + sse(delta(content="Hel"))
        + sse(delta(content="lo"))
    ).replace(b"\n", b"\r\n")
    parser = StreamParser()
    events = []
    for i in range(0, len(stream), 9):
        events += parser.feed(stream[i : i + 9])
    assert events == [
        Event("reasoning", "Think"),
        Event("reasoning", " more"),
        Event("content", "Hel"),
        Event("content", "lo"),
    ]


def test_parser_usage_done_and_garbage():
    usage = {"prompt_tokens": 10, "completion_tokens": 2}
    timings = {"predicted_per_second": 40.0}
    stream = b": keep-alive\n\ndata: {oops\n\nevent: x\n\n" + sse({"choices": [], "usage": usage, "timings": timings})
    parser = StreamParser()
    events = parser.feed(stream + b"data: [DONE]\n\n")
    assert events == [Event("usage", usage=usage, timings=timings), Event("done")]
    assert parser.feed(b"data: [DO") == [] and parser.finish() == []
    tail = StreamParser()
    tail.feed(b"data: [DONE]")
    assert tail.finish() == [Event("done")]


def test_error_message():
    gateway = json.dumps({"error": {"code": "memory_guard", "message": "The assigned models need 40 GB."}}).encode()
    assert error_message(507, gateway) == "The assigned models need 40 GB."
    assert error_message(500, json.dumps({"error": "boom"}).encode()) == "boom"
    assert error_message(502, b"<html>bad gateway</html>") == "The model server answered 502 Bad Gateway."
    assert error_message(599, b"") == "The model server answered 599 Error."


def test_format_stats():
    usage = {"prompt_tokens": 1512, "completion_tokens": 143, "prompt_tokens_details": {"cached_tokens": 1200}}
    line = format_stats(usage, {"predicted_per_second": 38.24}, 0.83)
    assert line == "1,512 prompt tokens (1,200 cached) · 143 reply tokens · 0.8 s to first token · 38.2 tok/s"
    no_cache = {"prompt_tokens": 5, "prompt_tokens_details": {"cached_tokens": 0}}
    assert format_stats(no_cache, None, None) == "5 prompt tokens"
    assert format_stats(None, None, 1.0) == "1.0 s to first token"
    assert format_stats(None, None, None) == ""


def test_model_choices():
    cached = {"org/a", "org/default", "org/b"}
    listed = ["org/default", "org/a", "org/missing", "org/a", "org/b"]
    items = model_choices("org/default", listed, cached.__contains__)
    assert items == [("Default (default)", "org/default"), ("org/a", "org/a"), ("org/b", "org/b")]
    # The default is listed (and sent by id) even before it's downloaded.
    assert model_choices("org/new", [], cached.__contains__) == [("Default (new)", "org/new")]


def test_default_model_and_migration(server):
    from snoozy_scribe import chat_client
    from snoozy_scribe.dictation.state import load_state
    from snoozy_scribe.server import models

    server(config={"models": {"chat": "org/role-model"}})
    assert chat_client.default_model() == models.default_model("chat")
    chat_client.migrate_default_model()
    assert chat_client.default_model() == "org/role-model"
    assert load_state()["chat_model_migrated"] is True
    # Separate from Sharing's chat role from now on, and migrated only once.
    models.update_server(lambda saved: saved.__setitem__("models", {"chat": "org/other"}))
    chat_client.set_default_model(None)
    chat_client.migrate_default_model()
    assert chat_client.default_model() == models.default_model("chat")
    chat_client.set_default_model("org/mine")
    assert chat_client.default_model() == "org/mine" and chat_client.has_default_model()


def test_migration_with_the_role_set_to_none(server):
    from snoozy_scribe import chat_client
    from snoozy_scribe.server import models

    server(config={"models": {"chat": None}})
    chat_client.migrate_default_model()
    assert chat_client.default_model() == models.default_model("chat")


# --- ChatStream (#235) ---------------------------------------------------------

SSE = (
    b'data: {"choices":[{"delta":{"reasoning_content":"Hmm."}}]}\n\n'
    b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
    b'data: {"choices":[{"delta":{"content":" there"}}]}\n\n'
    b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2},"timings":{"predicted_per_second":40}}\n\n'
    b"data: [DONE]\n\n"
)


@pytest.fixture
def chat(monkeypatch, fake_pool):
    records = []
    monkeypatch.setattr(stats, "record_safely", records.append)
    monkeypatch.setattr(models, "is_downloaded", lambda repo: True)
    monkeypatch.setattr(models, "effective_sampling", lambda repo: {})
    fake_pool.records = records
    return fake_pool


def serve(status=200, body=SSE, seen=None):
    def handler(request):
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(status, content=body, headers={"content-type": "text/event-stream"})

    return httpx.MockTransport(handler)


def test_stream_reply(chat):
    seen = []
    events = []
    body = build_request(HISTORY, "", "org/m", "low")
    outcome = ChatStream(chat, body, transport=serve(seen=seen)).run(lambda e, t: events.append(e))
    assert outcome.status == "done"
    assert [e.kind for e in events] == ["reasoning", "content", "content", "usage", "done"]
    assert outcome.usage["completion_tokens"] == 2 and outcome.ttft_s is not None
    assert chat.kept == [(SCRIBE_CHAT, "org/m", False)]
    assert chat.routed == [("org/m", SCRIBE_CHAT, SCRIBE)]
    assert [(lease.released, lease.loads) for lease in chat.leases] == [(1, [True])]
    assert isinstance(seen[0]["seed"], int)
    [record] = chat.records
    assert record["client"] == "Scribe Chat" and record["role"] == "chat" and record["status"] == 200
    assert record["remote"] is False and record["endpoint"] == "chat/completions"


def test_engine_error(chat):
    body = build_request(HISTORY, "", "org/m", "low")
    outcome = ChatStream(chat, body, transport=serve(500, b'{"error":{"message":"boom"}}')).run(lambda e, t: None)
    assert (outcome.status, outcome.message) == ("error", "boom")
    assert [(lease.released, lease.loads) for lease in chat.leases] == [(1, [False])]
    assert chat.records[0]["status"] == 500


@pytest.mark.parametrize("error", [MemoryNever("org/m", 10, 5, []), PoolError("Busy.")])
def test_pool_refusal(chat, error):
    chat.route_error = error
    outcome = ChatStream(chat, build_request(HISTORY, "", "org/m", "low"), transport=serve()).run(lambda e, t: None)
    assert (outcome.status, outcome.message) == ("error", error.message)
    assert chat.leases == [] and chat.records == []


def test_not_downloaded(chat, monkeypatch):
    monkeypatch.setattr(models, "is_downloaded", lambda repo: False)
    outcome = ChatStream(chat, build_request(HISTORY, "", "org/m", "low"), transport=serve()).run(lambda e, t: None)
    assert outcome.status == "error" and "isn't downloaded" in outcome.message
    assert chat.routed == [] and chat.kept == []


def test_stop_mid_reply(chat):
    stream = ChatStream(chat, build_request(HISTORY, "", "org/m", "low"), transport=serve())
    events = []

    def on_event(event, ttft):
        events.append(event)
        stream.stop()

    outcome = stream.run(on_event)
    assert outcome.status == "stopped" and len(events) == 1
    assert [lease.released for lease in chat.leases] == [1]
    assert len(chat.records) == 1


def test_stop_while_waiting(chat):
    stream = ChatStream(chat, build_request(HISTORY, "", "org/m", "low"), transport=serve())

    def stop_then_fail(pending):
        stream.stop()
        chat.start_error = PoolError("The request was cancelled.")

    chat.wait_hook = stop_then_fail
    assert stream.run(lambda e, t: None).status == "stopped"
    assert chat.pendings[0].cancelled == 1 and chat.leases == [] and chat.records == []
