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
`decode_tok_s`, `peak_memory_gb`; speech to text adds `audio_s`; text to
speech adds `input_chars`. A missing figure is null, never 0.

Stdlib only, so dictation can import it without FastAPI.
"""

from __future__ import annotations

import json
import logging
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


def record_safely(record: dict) -> None:
    """Append `record` to the store; a failure is logged, never raised."""
    try:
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
