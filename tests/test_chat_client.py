"""chat_client (#179): the Chat window's requests, stream parsing, errors,
stats line, model list and finding the server."""

import json

from snoozy_scribe import chat_client
from snoozy_scribe.chat_client import (
    Event,
    StreamParser,
    build_request,
    error_message,
    format_stats,
    model_choices,
    server_endpoint,
)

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


def test_headers():
    assert chat_client.headers(None)["X-Scribe-Client"] == "Scribe Chat"
    assert "Authorization" not in chat_client.headers(None)
    assert chat_client.headers("k")["Authorization"] == "Bearer k"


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


def test_server_endpoint(tmp_path):
    path = tmp_path / "server.json"
    assert server_endpoint(path) is None
    path.write_text("{not json")
    assert server_endpoint(path) is None
    path.write_text(json.dumps({"version": 1, "url": "http://127.0.0.1:52710/"}))
    assert server_endpoint(path) == ("http://127.0.0.1:52710", None)
    path.write_text(json.dumps({"url": "http://127.0.0.1:52710", "api_key": "secret"}))
    assert server_endpoint(path) == ("http://127.0.0.1:52710", "secret")
