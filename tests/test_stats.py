"""server/stats (#168): client names, the JSON-lines store, and the figures."""

import pytest

from snoozy_scribe.server import stats
from snoozy_scribe.server.stats import StatsStore, breakdown, client_name, summarize


def test_client_header_wins():
    assert client_name({"X-Scribe-Client": "  Wordsmith ", "User-Agent": "curl/8.7"}) == "Wordsmith"


def test_bad_client_header_falls_back_to_user_agent():
    assert client_name({"x-scribe-client": "x" * 65, "user-agent": "python-httpx/0.28"}) == "python-httpx"
    assert client_name({"x-scribe-client": "café", "user-agent": "Hermes 1.0"}) == "Hermes"
    assert client_name({"x-scribe-client": "   ", "user-agent": "curl/8.7.1"}) == "curl"


def test_no_name_is_unknown():
    assert client_name({}) == "unknown"
    assert client_name({"user-agent": "/1.0"}) == "unknown"


@pytest.fixture
def store(tmp_path):
    return StatsStore(tmp_path / "stats" / "requests.jsonl")


def test_append_load_round_trip(store):
    store.append({"ts": 1, "client": "a"})
    store.append({"ts": 2, "client": "b"})
    assert store.load() == [{"ts": 1, "client": "a"}, {"ts": 2, "client": "b"}]


def test_corrupt_lines_skipped(store):
    store.append({"ts": 1})
    with store.path.open("a") as f:
        f.write("{not json\n[1, 2]\n")
    store.append({"ts": 2})
    assert store.load() == [{"ts": 1}, {"ts": 2}]


def test_trim_keeps_the_newest_half(tmp_path):
    store = StatsStore(tmp_path / "requests.jsonl", max_bytes=200)
    for i in range(30):
        store.append({"i": i})
    kept = [r["i"] for r in store.load()]
    assert kept == list(range(kept[0], 30))
    assert store.path.stat().st_size <= 200
    assert 0 < kept[0] < 30


def test_clear(store):
    store.append({"ts": 1})
    store.clear()
    assert store.load() == []
    assert StatsStore(store.path.with_name("missing.jsonl")).load() == []


CHAT = {"role": "chat", "client": "a", "model": "m1", "status": 200}


def test_summarize_with_nulls():
    records = [
        {
            **CHAT,
            "ts": 1,
            "prompt_tokens": 100,
            "cached_tokens": None,
            "completion_tokens": 10,
            "decode_tok_s": 40.0,
            "ttft_s": None,
        },
        {**CHAT, "ts": 2, "prompt_tokens": None, "completion_tokens": None, "decode_tok_s": None, "ttft_s": 0.5},
        {**CHAT, "ts": 3, "status": 500},
    ]
    s = summarize(records)
    assert s["requests"] == 3 and s["errors"] == 1
    assert s["prompt_tokens"] == 100 and s["completion_tokens"] == 10
    assert s["cached_tokens"] is None and s["cache_efficiency"] is None
    assert s["avg_decode_tok_s"] == 40.0 and s["avg_ttft_s"] == 0.5
    assert s["avg_prefill_tok_s"] is None and s["audio_s"] is None and s["avg_rtf"] is None
    assert summarize([])["requests"] == 0


def test_cache_efficiency_counts_only_records_with_both():
    records = [
        {**CHAT, "prompt_tokens": 1000, "cached_tokens": 900},
        {**CHAT, "prompt_tokens": 1000, "cached_tokens": 100},
        {**CHAT, "prompt_tokens": 5000, "cached_tokens": None},
    ]
    assert summarize(records)["cache_efficiency"] == pytest.approx(0.5)


def test_avg_rtf():
    records = [
        {"role": "stt", "elapsed_s": 1.0, "audio_s": 10.0},
        {"role": "stt", "elapsed_s": 3.0, "audio_s": 10.0},
        {"role": "stt", "elapsed_s": 3.0, "audio_s": None},
        {"role": "chat", "elapsed_s": 3.0, "audio_s": 1.0},
    ]
    s = summarize(records)
    assert s["avg_rtf"] == pytest.approx(0.2)
    assert s["audio_s"] == 21.0


def test_filters():
    records = [{**CHAT, "ts": 1}, {**CHAT, "ts": 5, "client": "b"}, {**CHAT, "ts": 6, "role": "stt", "model": "w"}]
    assert summarize(records, since=5)["requests"] == 2
    assert summarize(records, client="b")["requests"] == 1
    assert summarize(records, role="stt", model="w")["requests"] == 1
    assert summarize(records, role="tts")["requests"] == 0


def test_breakdown_order():
    records = [{**CHAT, "client": "b"}, {**CHAT, "client": "a"}, {**CHAT, "client": "b"}, {**CHAT, "client": None}]
    rows = breakdown(records, "client")
    assert [(name, s["requests"]) for name, s in rows] == [("b", 2), ("a", 1), ("unknown", 1)]
    assert [name for name, _s in breakdown(records, "model", client="a")] == ["m1"]
    with pytest.raises(ValueError):
        breakdown(records, "status")


def test_store_is_under_data_dir():
    assert stats.store().path.parts[-2:] == ("stats", "requests.jsonl")


# --- usage taps -------------------------------------------------------------

import json  # noqa: E402

from snoozy_scribe.server.stats import JSONUsageTap, SSEUsageTap  # noqa: E402


def sse(obj, end=b"\n\n") -> bytes:
    return b"data: " + json.dumps(obj).encode() + end


ROLE_CHUNK = {"choices": [{"delta": {"role": "assistant", "content": ""}}], "usage": None}
TEXT_CHUNK = {"choices": [{"delta": {"content": "Hi"}}], "usage": None, "timings": {"predicted_per_second": 9.0}}
USAGE_CHUNK = {
    "choices": [],
    "usage": {"prompt_tokens": 25, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 4}},
    "timings": {"prompt_per_second": 65.0, "predicted_per_second": 42.0, "peak_memory": 32.7},
}
STREAM = sse(ROLE_CHUNK) + sse(TEXT_CHUNK) + sse(USAGE_CHUNK) + b"data: [DONE]\n\n"


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def run(tap, chunks, clock=None, step=0.0):
    out = b""
    for chunk in chunks:
        if clock is not None:
            clock.now += step
        out += tap.feed(chunk)
    return out + tap.finish()


def test_events_split_across_chunks():
    tap = SSEUsageTap(strip_usage=False)
    pieces = [STREAM[i : i + 7] for i in range(0, len(STREAM), 7)]
    assert run(tap, pieces) == STREAM
    assert tap.usage == USAGE_CHUNK["usage"] and tap.timings == USAGE_CHUNK["timings"]


def test_crlf_line_endings():
    stream = STREAM.replace(b"\n", b"\r\n")
    tap = SSEUsageTap(strip_usage=True)
    out = run(tap, [stream[i : i + 5] for i in range(0, len(stream), 5)])
    assert tap.usage["prompt_tokens"] == 25
    assert b'"choices": []' not in out and out.endswith(b"data: [DONE]\r\n\r\n")


def test_usage_stripped_or_kept():
    stripped = SSEUsageTap(strip_usage=True)
    assert run(stripped, [STREAM]) == sse(ROLE_CHUNK) + sse(TEXT_CHUNK) + b"data: [DONE]\n\n"
    kept = SSEUsageTap(strip_usage=False)
    assert run(kept, [STREAM]) == STREAM
    assert stripped.usage == kept.usage


def test_null_usage_chunks_never_stripped():
    tap = SSEUsageTap(strip_usage=True)
    empty_null = {"choices": [], "usage": None}
    assert run(tap, [sse(empty_null) + sse(TEXT_CHUNK)]) == sse(empty_null) + sse(TEXT_CHUNK)
    assert tap.usage is None and tap.timings is None


def test_ttft_from_first_non_empty_delta():
    clock = Clock()
    tap = SSEUsageTap(clock=clock)
    clock.now = 1.0
    tap.feed(sse(ROLE_CHUNK))
    clock.now = 2.5
    tap.feed(sse({"choices": [{"delta": {"reasoning_content": "hmm"}}], "usage": None}))
    clock.now = 4.0
    tap.feed(sse(TEXT_CHUNK))
    assert tap.ttft_s == 2.5


def test_malformed_json_passes_through():
    tap = SSEUsageTap(strip_usage=True)
    stream = b"data: {oops\n\n: comment\n\n" + sse(USAGE_CHUNK, end=b"")
    assert run(tap, [stream]) == b"data: {oops\n\n: comment\n\n"
    assert tap.usage["completion_tokens"] == 3


def test_json_tap_reads_usage():
    reply = {
        "choices": [{"message": {"content": "x"}}],
        "usage": USAGE_CHUNK["usage"],
        "timings": USAGE_CHUNK["timings"],
    }
    body = json.dumps(reply).encode()
    tap = JSONUsageTap()
    assert run(tap, [body[:10], body[10:]]) == body
    assert tap.usage["prompt_tokens"] == 25 and tap.timings["peak_memory"] == 32.7


def test_over_limit_json_gives_no_usage():
    body = json.dumps({"usage": {"prompt_tokens": 1}, "pad": "x" * 100}).encode()
    tap = JSONUsageTap(limit=50)
    assert run(tap, [body[:40], body[40:]]) == body
    assert tap.usage is None


# --- Status formatting --------------------------------------------------------

from snoozy_scribe.server.stats import format_client, format_summary  # noqa: E402


def test_format_summary_full():
    summary = {
        "requests": 1234,
        "errors": 1,
        "prompt_tokens": 12345,
        "cached_tokens": 10000,
        "cache_efficiency": 0.81,
        "completion_tokens": 999,
        "avg_prefill_tok_s": 65.04,
        "avg_decode_tok_s": 42.0,
        "avg_ttft_s": 0.83,
        "audio_s": 123.45,
        "avg_rtf": 0.123,
        "input_chars": 1500,
    }
    assert dict(format_summary(summary)) == {
        "Requests": "1,234 (1 error)",
        "Prompt tokens": "12,345 (10,000 cached, 81%)",
        "Completion tokens": "999",
        "Prefill": "65.0 tok/s",
        "Decode": "42.0 tok/s",
        "Time to first token": "0.8 s",
        "Audio transcribed": "123.5 s (real-time factor 0.12)",
        "Speech characters": "1,500",
    }


def test_format_summary_nulls_are_dashes():
    rows = dict(format_summary(stats.summarize([])))
    assert rows["Requests"] == "0"
    assert all(value == "—" for label, value in rows.items() if label != "Requests")


def test_format_client():
    line = format_client("Wordsmith", {"requests": 2, "avg_decode_tok_s": 41.96})
    assert line == "Wordsmith: 2 requests, decode 42.0 tok/s"
    assert format_client("curl", {"requests": 1, "avg_decode_tok_s": None}) == "curl: 1 request"


# --- thermal state (#165) -----------------------------------------------------

import builtins  # noqa: E402


def test_record_gets_the_thermal_state(store, monkeypatch):
    monkeypatch.setattr(stats, "store", lambda: store)
    monkeypatch.setattr(stats, "thermal_state", lambda: "fair")
    stats.record_safely({"ts": 1.0, "role": "chat"})
    stats.record_safely({"ts": 2.0, "role": "chat", "thermal": "serious"})
    assert [r["thermal"] for r in store.load()] == ["fair", "serious"]


def test_thermal_state_is_a_word_or_none():
    assert stats.thermal_state() in (*stats.THERMAL_STATES, None)


def test_thermal_state_none_without_foundation(monkeypatch):
    real_import = builtins.__import__

    def failing(name, *args, **kwargs):
        if name == "Foundation":
            raise ImportError("no Foundation")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", failing)
    assert stats.thermal_state() is None
