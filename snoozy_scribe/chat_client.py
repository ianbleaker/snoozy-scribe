"""The Chat window's talk with a model engine (#179): building a chat
request, streaming it to the engine, reading the reply, and wording errors
and per-reply stats. The window (chat_window.py) does the AppKit.

Since #235 the window never goes through the gateway, so it works whatever
Sharing is set to. `ChatStream` takes a lease from the engine pool as the
SCRIBE_CHAT owner, at SCRIBE priority, and posts to the engine itself, as
dictation does. It does what the gateway did for it: the downloaded check,
the model's sampling and a seed (`engine_body`), and the serving-stats
record.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus

import httpx

from snoozy_scribe.server import models, stats
from snoozy_scribe.server.engine import EngineStartError
from snoozy_scribe.server.pool import SCRIBE, SCRIBE_CHAT, PoolError

MAX_TOKENS = 4096
# Stops long thinking before it eats the whole reply (the Unbound Qwen4
# card's advice).
THINKING_BUDGET = 5000
CLIENT_NAME = "Scribe Chat"
EFFORTS = [("Off", "off"), ("Low", "low"), ("High", "high")]
DEFAULT_EFFORT = "low"

_EVENT_END = re.compile(rb"\r?\n\r?\n")


def build_request(history: list[dict], system_prompt: str, model: str, effort: str) -> dict:
    """A streamed chat/completions body. Earlier turns go back as content
    only, never their reasoning. No sampling fields: the server's defaults
    and per-model overrides apply."""
    messages = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages += [{"role": turn["role"], "content": turn["content"]} for turn in history]
    body = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": MAX_TOKENS,
        "reasoning_effort": effort,
    }
    if effort != "off":
        body["thinking_budget"] = THINKING_BUDGET
    return body


def engine_body(body: dict) -> dict:
    """`body` as the engine gets it: the model's sampling (Settings' per-model
    overrides, else the checkpoint's) and a random seed filled in, as the
    gateway does for other apps. A copy; `body` is unchanged."""
    sent = dict(body)
    models.apply_sampling_defaults("chat/completions", sent, models.effective_sampling(sent["model"]))
    models.apply_seed("chat/completions", sent)
    return sent


@dataclass
class Event:
    """One thing a streamed reply said: `content` or `reasoning` text, the
    `usage` (with `timings`), or `done`."""

    kind: str
    text: str = ""
    usage: dict | None = None
    timings: dict | None = field(default=None)


class StreamParser:
    """Turns a chat/completions SSE stream into Events, across chunk
    boundaries and with either line ending. Comments, non-JSON and unknown
    lines are skipped."""

    def __init__(self) -> None:
        self._buffer = b""

    def feed(self, chunk: bytes) -> list[Event]:
        self._buffer += chunk
        events: list[Event] = []
        while True:
            match = _EVENT_END.search(self._buffer)
            if match is None:
                return events
            raw, self._buffer = self._buffer[: match.start()], self._buffer[match.end() :]
            events += self._parse(raw)

    def finish(self) -> list[Event]:
        """Events in a last block the stream didn't end with a blank line."""
        rest, self._buffer = self._buffer, b""
        return self._parse(rest) if rest.strip() else []

    @staticmethod
    def _parse(raw: bytes) -> list[Event]:
        lines = [line[5:].lstrip() for line in raw.splitlines() if line.startswith(b"data:")]
        data = b"\n".join(lines).strip()
        if not data:
            return []
        if data == b"[DONE]":
            return [Event("done")]
        try:
            chunk = json.loads(data)
        except ValueError:
            return []
        if not isinstance(chunk, dict):
            return []
        events = []
        choices = chunk.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            delta = choices[0].get("delta")
            if isinstance(delta, dict):
                # mlx_vlm sends both names for the same text; take one.
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if isinstance(reasoning, str) and reasoning:
                    events.append(Event("reasoning", reasoning))
                content = delta.get("content")
                if isinstance(content, str) and content:
                    events.append(Event("content", content))
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            timings = chunk.get("timings")
            events.append(Event("usage", usage=usage, timings=timings if isinstance(timings, dict) else None))
        return events


def error_message(status: int, body: bytes) -> str:
    """A failed reply in words: the engine's `error.message`, else the
    HTTP status."""
    try:
        data = json.loads(body)
    except ValueError:
        data = None
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str) and error["message"]:
            return error["message"]
        if isinstance(error, str) and error:
            return error
        if isinstance(data.get("detail"), str) and data["detail"]:
            return data["detail"]
    try:
        phrase = HTTPStatus(status).phrase
    except ValueError:
        phrase = "Error"
    return f"The model server answered {status} {phrase}."


UNREACHABLE = "Couldn't reach the model engine."


@dataclass
class Outcome:
    """How a ChatStream run ended: `status` "done", "stopped" or "error"
    (with `message`), and the reply's last usage, timings and time to
    first token."""

    status: str
    message: str | None = None
    usage: dict | None = None
    timings: dict | None = None
    ttft_s: float | None = None


class ChatStream:
    """One chat reply, streamed from a pool engine. run() blocks (a worker
    thread); stop() may come from any thread, any number of times."""

    def __init__(self, pool, body: dict, transport: httpx.BaseTransport | None = None) -> None:
        self._pool = pool
        self._body = body
        self._transport = transport
        self._lock = threading.Lock()
        self._stopped = False
        self._pending = None
        self._response: httpx.Response | None = None

    @property
    def stopped(self) -> bool:
        return self._stopped

    def stop(self) -> None:
        """Give the reply up: a queued or loading request leaves the queue,
        a streaming one closes."""
        with self._lock:
            self._stopped = True
            pending, response = self._pending, self._response
        if pending is not None:
            pending.cancel()
        if response is not None:
            try:
                response.close()
            except Exception:
                pass

    def run(self, on_event: Callable[[Event, float | None], None]) -> Outcome:
        """Send the request and call on_event(event, ttft_s) for each parsed
        event. Returns how it ended; never raises for a model or engine
        failure."""
        model = self._body["model"]
        # From Send, as before: a Keep loaded pin's warm-up counts.
        started = time.monotonic()
        if not models.is_downloaded(model):
            return Outcome("error", f"{model} isn't downloaded. Download it in Settings › Models.")
        # Keep loaded pins it now (blocking while it warms); the popup's
        # previous model only loses Chat's ownership (#235).
        self._pool.keep_for_scribe(SCRIBE_CHAT, model, stop_old=False)
        if self._stopped:
            return Outcome("stopped")
        try:
            pending = self._pool.route(model, SCRIBE_CHAT, SCRIBE)
        except PoolError as e:
            return Outcome("error", e.message)
        with self._lock:
            self._pending = pending
            stopped = self._stopped
        if stopped:
            pending.cancel()
        try:
            lease = pending.wait()
        except (PoolError, EngineStartError) as e:
            return Outcome("stopped") if self._stopped else Outcome("error", e.message)
        try:
            return self._stream(lease, model, started, on_event)
        finally:
            lease.release()

    def _stream(self, lease, model: str, started: float, on_event) -> Outcome:
        parser = StreamParser()
        usage = timings = ttft = None
        status = None
        outcome = None
        try:
            url = f"{lease.base_url}/v1/chat/completions"
            with httpx.Client(transport=self._transport, timeout=httpx.Timeout(None, connect=10.0)) as client:
                with client.stream("POST", url, json=engine_body(self._body)) as response:
                    status = response.status_code
                    lease.load_done(status < 400)
                    with self._lock:
                        self._response = response
                        stopped = self._stopped
                    if stopped:
                        outcome = Outcome("stopped")
                    elif status >= 400:
                        outcome = Outcome("error", error_message(status, response.read()))
                    else:
                        for chunk in response.iter_bytes():
                            if self._stopped:
                                break
                            for event in parser.feed(chunk):
                                if self._stopped:
                                    break
                                if ttft is None and event.kind in ("content", "reasoning"):
                                    ttft = time.monotonic() - started
                                if event.kind == "usage":
                                    usage, timings = event.usage, event.timings
                                on_event(event, ttft)
                        if not self._stopped:
                            for event in parser.finish():
                                if event.kind == "usage":
                                    usage, timings = event.usage, event.timings
                                on_event(event, ttft)
        except Exception:
            if status is None:
                lease.load_done(False)
            if not self._stopped:
                outcome = Outcome("error", UNREACHABLE)
        finally:
            with self._lock:
                self._response = None
        if outcome is None:
            outcome = Outcome("stopped" if self._stopped else "done")
        outcome.usage, outcome.timings, outcome.ttft_s = usage, timings, ttft
        if status is not None:
            record = {
                "ts": time.time(),
                "client": CLIENT_NAME,
                "remote": False,
                "role": "chat",
                "model": model,
                "endpoint": "chat/completions",
                "status": status,
                "elapsed_s": round(time.monotonic() - started, 3),
                **stats.usage_figures(usage, timings),
                "ttft_s": ttft,
            }
            stats.record_safely(record)
        return outcome


def _number(value) -> float | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def format_stats(usage: dict | None, timings: dict | None, ttft_s: float | None) -> str:
    """The line under a reply: `512 prompt tokens (1,800 cached) · 143 reply
    tokens · 0.8 s to first token · 38.2 tok/s`, leaving out what's missing."""
    usage = usage if isinstance(usage, dict) else {}
    timings = timings if isinstance(timings, dict) else {}
    parts = []
    prompt = _number(usage.get("prompt_tokens"))
    if prompt is not None:
        text = f"{int(prompt):,} prompt tokens"
        details = usage.get("prompt_tokens_details")
        cached = _number(details.get("cached_tokens")) if isinstance(details, dict) else None
        if cached:
            text += f" ({int(cached):,} cached)"
        parts.append(text)
    reply = _number(usage.get("completion_tokens"))
    if reply is not None:
        parts.append(f"{int(reply):,} reply tokens")
    if ttft_s is not None:
        parts.append(f"{ttft_s:.1f} s to first token")
    speed = _number(timings.get("predicted_per_second"))
    if speed:
        parts.append(f"{speed:.1f} tok/s")
    return " · ".join(parts)


def model_choices(default: str, choices: list[str], downloaded: Callable[[str], bool]) -> list[tuple[str, str]]:
    """The model popup's (label, model) items: "Default (<short name>)",
    sending the default's repo id, then each other downloaded repo by id."""
    items = [(f"Default ({default.rsplit('/', 1)[-1]})", default)]
    seen = {default}
    for repo in choices:
        if repo in seen or not repo or not downloaded(repo):
            continue
        seen.add(repo)
        items.append((repo, repo))
    return items


# --- the window's default model (#219) ----------------------------------------
# `chat.model` in data/dictation-state.json, separate from Sharing's chat role
# (server.models.chat), which is for other apps only.

CHAT_KEY = "chat"
MIGRATED_KEY = "chat_model_migrated"


def _chat_state() -> dict:
    from snoozy_scribe.dictation.state import load_state

    section = load_state().get(CHAT_KEY)
    return section if isinstance(section, dict) else {}


def has_default_model() -> bool:
    """Whether the default was chosen (Reset has something to undo)."""
    model = _chat_state().get("model")
    return isinstance(model, str) and bool(model)


def default_model() -> str:
    """The Chat window's default model: `chat.model`, else the server's
    chat default."""
    if has_default_model():
        return _chat_state()["model"]
    from snoozy_scribe.server import models

    return models.default_model("chat")


def set_default_model(repo: str | None) -> None:
    """Save the Chat window's default model; None goes back to the server's
    chat default."""
    from snoozy_scribe.dictation.state import update_state

    section = _chat_state()
    if repo:
        section["model"] = repo
    else:
        section.pop("model", None)
    update_state(**{CHAT_KEY: section or None})


def migrate_default_model() -> None:
    """Once: the window used Sharing's chat role, so its default starts as
    that role's model, and nothing changes on upgrade."""
    from snoozy_scribe.dictation.state import load_state, update_state
    from snoozy_scribe.server import models

    if load_state().get(MIGRATED_KEY) is True:
        return
    assigned = models.assigned("chat")
    if assigned and not has_default_model():
        set_default_model(assigned)
    update_state(**{MIGRATED_KEY: True})
