"""Serving stats (#168): one record per request the models served, kept in
`data/stats/requests.jsonl`, and the figures Settings and
`GET /scribe/v1/stats` show.

The gateway records each proxied request (it knows the client, outlives the
engine's restarts and needs no engine patch); dictation records its own
Whisper and cleanup runs. Records hold counts and timings only, never
prompts, replies or file names, so the file can be shared.

A record: `ts`, `client`, `remote`, `role` (chat, stt, tts, cleanup),
`model`, `endpoint`, `status`, `elapsed_s`; chat adds `prompt_tokens`,
`cached_tokens`, `completion_tokens`, `ttft_s`, `prefill_tok_s`,
`decode_tok_s`, `peak_memory_gb`; cleanup carries the same token figures
as chat (`prompt_tokens`, `cached_tokens`, `completion_tokens`) plus
`prefill_tok_s` and `decode_tok_s`; speech to text adds `audio_s`; text to
speech adds `input_chars`. A missing figure is null, never 0.

Stdlib only, so dictation can import it without FastAPI.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Iterable, Mapping
from pathlib import Path

from snoozy_scribe import paths

log = logging.getLogger(__name__)

# "Session" figures count from here: when the app (or dev server) started.
SESSION_START = time.time()

MAX_BYTES = 20 * 1024 * 1024
CLIENT_HEADER = "x-scribe-client"
CLIENT_MAX = 64
UNKNOWN = "unknown"


def _clean_name(value: str | None) -> str | None:
    """`value` trimmed, if it's 1-64 printable ASCII characters; else None."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or len(value) > CLIENT_MAX or not all(" " <= ch <= "~" for ch in value):
        return None
    return value


def client_name(headers: Mapping[str, str]) -> str:
    """Who sent a request: the `X-Scribe-Client` header, else the
    User-Agent's first product token (`curl`, `python-httpx`), else
    "unknown"."""
    lowered = {str(k).lower(): v for k, v in headers.items()}
    name = _clean_name(lowered.get(CLIENT_HEADER))
    if name:
        return name
    agent = lowered.get("user-agent")
    if isinstance(agent, str):
        token = agent.strip().replace("/", " ").split(" ", 1)[0]
        name = _clean_name(token)
        if name:
            return name
    return UNKNOWN


class StatsStore:
    """An append-only JSON-lines file, safe across threads. Past `max_bytes`
    an append rewrites it keeping the newest half of its lines."""

    def __init__(self, path: Path, max_bytes: int = MAX_BYTES) -> None:
        self.path = Path(path)
        self.max_bytes = max_bytes
        self._lock = threading.Lock()

    def append(self, record: dict) -> None:
        line = json.dumps(record, separators=(",", ":")) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(line)
            if self.path.stat().st_size > self.max_bytes:
                self._trim()

    def _trim(self) -> None:
        lines = self.path.read_text().splitlines(keepends=True)
        keep = lines[len(lines) // 2 :]
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text("".join(keep))
        tmp.replace(self.path)

    def load(self) -> list[dict]:
        """Every readable record, oldest first; bad lines are skipped."""
        with self._lock:
            try:
                text = self.path.read_text()
            except FileNotFoundError:
                return []
        records = []
        for line in text.splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                records.append(record)
        return records

    def clear(self) -> None:
        with self._lock:
            if self.path.exists():
                self.path.write_text("")


_store: StatsStore | None = None
_store_lock = threading.Lock()


def store() -> StatsStore:
    """The app's stats file, `data/stats/requests.jsonl`."""
    global _store
    with _store_lock:
        if _store is None:
            _store = StatsStore(paths.DATA_DIR / "stats" / "requests.jsonl")
        return _store


THERMAL_STATES = ("nominal", "fair", "serious", "critical")


def thermal_state() -> str | None:
    """The Mac's thermal state (NSProcessInfo.thermalState) as a word, or
    None when Foundation can't be imported or the value is unknown."""
    try:
        from Foundation import NSProcessInfo

        value = int(NSProcessInfo.processInfo().thermalState())
    except Exception:
        return None
    return THERMAL_STATES[value] if 0 <= value < len(THERMAL_STATES) else None


def record_safely(record: dict) -> None:
    """Append `record` to the store, with the thermal state it ran under
    (#165, recorded only); a failure is logged, never raised."""
    try:
        record.setdefault("thermal", thermal_state())
        store().append(record)
    except Exception:
        log.exception("stats: couldn't record a request")


# --- figures ----------------------------------------------------------------


def _numbers(records: Iterable[dict], key: str) -> list[float]:
    values = []
    for record in records:
        value = record.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            values.append(value)
    return values


def _sum(records: list[dict], key: str):
    values = _numbers(records, key)
    return sum(values) if values else None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _filtered(records: Iterable[dict], since=None, client=None, role=None, model=None) -> list[dict]:
    chosen = []
    for record in records:
        if since is not None and not (isinstance(record.get("ts"), (int, float)) and record["ts"] >= since):
            continue
        if client is not None and record.get("client") != client:
            continue
        if role is not None and record.get("role") != role:
            continue
        if model is not None and record.get("model") != model:
            continue
        chosen.append(record)
    return chosen


def summarize(records: Iterable[dict], since=None, client=None, role=None, model=None) -> dict:
    """Totals and averages over the records matching the filters. Means skip
    null figures; a sum or mean with nothing to count is None."""
    chosen = _filtered(records, since, client, role, model)
    both = [r for r in chosen if _numbers([r], "prompt_tokens") and _numbers([r], "cached_tokens")]
    prompt_with_cache = sum(r["prompt_tokens"] for r in both)
    rtfs = []
    for record in chosen:
        if record.get("role") != "stt":
            continue
        elapsed, audio = _numbers([record], "elapsed_s"), _numbers([record], "audio_s")
        if elapsed and audio and audio[0] > 0:
            rtfs.append(elapsed[0] / audio[0])
    return {
        "requests": len(chosen),
        "errors": sum(1 for r in chosen if _numbers([r], "status") and r["status"] >= 400),
        "prompt_tokens": _sum(chosen, "prompt_tokens"),
        "cached_tokens": _sum(chosen, "cached_tokens"),
        "cache_efficiency": (
            sum(r["cached_tokens"] for r in both) / prompt_with_cache if both and prompt_with_cache > 0 else None
        ),
        "completion_tokens": _sum(chosen, "completion_tokens"),
        "avg_prefill_tok_s": _mean(_numbers(chosen, "prefill_tok_s")),
        "avg_decode_tok_s": _mean(_numbers(chosen, "decode_tok_s")),
        "avg_ttft_s": _mean(_numbers(chosen, "ttft_s")),
        "audio_s": _sum(chosen, "audio_s"),
        "avg_rtf": _mean(rtfs),
        "input_chars": _sum(chosen, "input_chars"),
    }


def breakdown(
    records: Iterable[dict], by: str, since=None, client=None, role=None, model=None
) -> list[tuple[str, dict]]:
    """summarize() per distinct `by` value ("client", "role" or "model"),
    most requests first."""
    if by not in ("client", "role", "model"):
        raise ValueError(f"can't break down by {by!r}")
    groups: dict[str, list[dict]] = {}
    for record in _filtered(records, since, client, role, model):
        groups.setdefault(str(record.get(by) or UNKNOWN), []).append(record)
    rows = [(name, summarize(group)) for name, group in groups.items()]
    rows.sort(key=lambda row: (-row[1]["requests"], row[0]))
    return rows


# --- reading usage out of engine replies --------------------------------------

_EVENT_END = re.compile(rb"\r?\n\r?\n")
JSON_LIMIT = 8 * 1024 * 1024


def _event_data(event: bytes):
    """The JSON of an SSE event's `data:` lines, or None (no data, [DONE],
    not JSON, not an object)."""
    lines = [line[5:].lstrip() for line in event.splitlines() if line.startswith(b"data:")]
    if not lines:
        return None
    data = b"\n".join(lines).strip()
    if not data or data == b"[DONE]":
        return None
    try:
        parsed = json.loads(data)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _has_output(choices) -> bool:
    """Whether a chunk's first choice carries reply or reasoning text (not
    just the role)."""
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return False
    delta = choices[0].get("delta")
    if not isinstance(delta, dict):
        return False
    return any(isinstance(delta.get(key), str) and delta[key] for key in ("content", "reasoning_content", "reasoning"))


class SSEUsageTap:
    """Watches a streamed chat reply as it's relayed: the time to the first
    reply or reasoning text, and the `usage`/`timings` of the usage event
    (`"choices": []` with a non-null `usage`; every other chunk has
    `"usage": null`). With `strip_usage` that one event is dropped, for a
    client that didn't ask for it. Everything else passes through as is."""

    def __init__(self, strip_usage: bool = False, clock=time.monotonic, started: float | None = None) -> None:
        self.strip_usage = strip_usage
        self._clock = clock
        self.started = clock() if started is None else started
        self.ttft_s: float | None = None
        self.usage: dict | None = None
        self.timings: dict | None = None
        self._buffer = b""

    def feed(self, chunk: bytes) -> bytes:
        """The bytes to relay now: every whole event so far."""
        self._buffer += chunk
        out = []
        while True:
            match = _EVENT_END.search(self._buffer)
            if match is None:
                break
            event, self._buffer = self._buffer[: match.end()], self._buffer[match.end() :]
            out.append(self._event(event))
        return b"".join(out)

    def finish(self) -> bytes:
        """The rest, at the end of the stream (an event without its blank line)."""
        rest, self._buffer = self._buffer, b""
        return self._event(rest) if rest else b""

    def _event(self, event: bytes) -> bytes:
        data = _event_data(event)
        if data is None:
            return event
        choices = data.get("choices")
        usage = data.get("usage")
        if choices == [] and isinstance(usage, dict):
            self.usage = usage
            if isinstance(data.get("timings"), dict):
                self.timings = data["timings"]
            return b"" if self.strip_usage else event
        if self.ttft_s is None and _has_output(choices):
            self.ttft_s = self._clock() - self.started
        return event


class JSONUsageTap:
    """Collects a non-streamed JSON reply (up to `limit` bytes; past that it
    gives up quietly) to read its `usage` and `timings` at the end."""

    def __init__(self, limit: int = JSON_LIMIT) -> None:
        self.limit = limit
        self.usage: dict | None = None
        self.timings: dict | None = None
        self._parts: list[bytes] | None = []
        self._size = 0

    def feed(self, chunk: bytes) -> bytes:
        if self._parts is not None:
            self._size += len(chunk)
            if self._size > self.limit:
                self._parts = None
            else:
                self._parts.append(chunk)
        return chunk

    def finish(self) -> bytes:
        if self._parts:
            try:
                data = json.loads(b"".join(self._parts))
            except ValueError:
                data = None
            if isinstance(data, dict):
                if isinstance(data.get("usage"), dict):
                    self.usage = data["usage"]
                if isinstance(data.get("timings"), dict):
                    self.timings = data["timings"]
        self._parts = None
        return b""


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def usage_figures(usage: dict | None, timings: dict | None) -> dict:
    """A chat record's token and speed figures from the engine's `usage` and
    `timings` (OpenAI chat or Responses names), null where absent."""
    usage = usage if isinstance(usage, dict) else {}
    timings = timings if isinstance(timings, dict) else {}
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, dict):
        details = usage.get("input_tokens_details")
    prompt = usage.get("prompt_tokens", usage.get("input_tokens"))
    completion = usage.get("completion_tokens", usage.get("output_tokens"))
    peak = _number(timings.get("peak_memory"))
    return {
        "prompt_tokens": _number(prompt),
        "cached_tokens": _number(details.get("cached_tokens")) if isinstance(details, dict) else None,
        "completion_tokens": _number(completion),
        "prefill_tok_s": _number(timings.get("prompt_per_second")),
        "decode_tok_s": _number(timings.get("predicted_per_second")),
        # mlx_vlm reports 0.0 when it didn't measure.
        "peak_memory_gb": peak if peak else None,
    }


def model_label(path) -> str:
    """A model's name for a record: a Hub repo id as is, the repo id of a
    hub-cache snapshot path (`models--org--name`), else the folder name."""
    text = str(path)
    if text.count("/") == 1 and not text.startswith(("/", "~", ".")) and not Path(text).expanduser().exists():
        return text
    parts = Path(path).parts
    for part in parts:
        if part.startswith("models--"):
            return part[len("models--") :].replace("--", "/")
    return parts[-1] if parts else str(path)


PERIODS = ("session", "all")


def report(records: list[dict], period: str = "session", client=None, role=None, model=None) -> dict:
    """GET /scribe/v1/stats's body: the period's summary under the filters,
    breakdowns by client, role and model, and the distinct values seen in
    the period (for pickers)."""
    if period not in PERIODS:
        raise ValueError(f"period must be one of {', '.join(PERIODS)}")
    since = SESSION_START if period == "session" else None
    in_period = _filtered(records, since=since)
    filters = {"client": client, "role": role, "model": model}

    def rows(by: str) -> list[dict]:
        return [{"name": name, **figures} for name, figures in breakdown(in_period, by, **filters)]

    def seen(key: str) -> list[str]:
        return sorted({str(r.get(key) or UNKNOWN) for r in in_period})

    return {
        "period": period,
        "session_start": SESSION_START,
        "summary": summarize(in_period, **filters),
        "by_client": rows("client"),
        "by_role": rows("role"),
        "by_model": rows("model"),
        "clients": seen("client"),
        "roles": seen("role"),
        "models": seen("model"),
    }


# --- Settings › Sharing › Status -----------------------------------------------

DASH = "—"


def _count(value) -> str:
    return DASH if value is None else f"{int(round(value)):,}"


def _one(value, unit: str) -> str:
    return DASH if value is None else f"{value:,.1f} {unit}"


def format_summary(summary: dict) -> list[tuple[str, str]]:
    """The Status group's figure rows (label, value): thousands separators,
    one decimal for speeds and seconds, a whole percent for cache
    efficiency, and an em dash for anything not measured."""
    errors = summary.get("errors") or 0
    requests = _count(summary.get("requests"))
    if errors:
        requests += f" ({errors:,} error{'s' if errors != 1 else ''})"
    prompt = _count(summary.get("prompt_tokens"))
    if summary.get("prompt_tokens") is not None and summary.get("cached_tokens") is not None:
        efficiency = summary.get("cache_efficiency")
        share = f", {efficiency:.0%}" if efficiency is not None else ""
        prompt += f" ({_count(summary['cached_tokens'])} cached{share})"
    audio = _one(summary.get("audio_s"), "s")
    if summary.get("audio_s") is not None and summary.get("avg_rtf") is not None:
        audio += f" (real-time factor {summary['avg_rtf']:.2f})"
    return [
        ("Requests", requests),
        ("Prompt tokens", prompt),
        ("Completion tokens", _count(summary.get("completion_tokens"))),
        ("Prefill", _one(summary.get("avg_prefill_tok_s"), "tok/s")),
        ("Decode", _one(summary.get("avg_decode_tok_s"), "tok/s")),
        ("Time to first token", _one(summary.get("avg_ttft_s"), "s")),
        ("Audio transcribed", audio),
        ("Speech characters", _count(summary.get("input_chars"))),
    ]


def format_client(name: str, summary: dict) -> str:
    """One "By client" line: requests and decode speed."""
    requests = summary.get("requests") or 0
    line = f"{name}: {requests:,} request{'s' if requests != 1 else ''}"
    if summary.get("avg_decode_tok_s") is not None:
        line += f", decode {summary['avg_decode_tok_s']:,.1f} tok/s"
    return line
