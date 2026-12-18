"""The Chat window's talk with the model server (#179): finding the gateway,
building a chat request, reading its streamed reply, and wording errors and
per-reply stats. Pure apart from reading server.json; the window
(chat_window.py) does the I/O and the AppKit.

The window is an ordinary gateway client: it names itself with
`X-Scribe-Client`, sends the API key when there is one, and sends no
sampling, so the server's defaults and Settings' per-model overrides apply.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path

from snoozy_scribe.server import models

MAX_TOKENS = 4096
# Stops long thinking before it eats the whole reply (the Unbound Qwen4
# card's advice).
THINKING_BUDGET = 5000
CLIENT_NAME = "Scribe Chat"
EFFORTS = [("Off", "off"), ("Low", "low"), ("High", "high")]
DEFAULT_EFFORT = "low"

_EVENT_END = re.compile(rb"\r?\n\r?\n")


def server_endpoint(path: Path | None = None) -> tuple[str, str | None] | None:
    """The gateway's (url, api_key) from server.json, or None when the server
    is off (no file) or the file can't be read."""
    if path is None:
        from snoozy_scribe.server.discovery import DISCOVERY_PATH

        path = DISCOVERY_PATH
    try:
        info = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(info, dict) or not isinstance(info.get("url"), str) or not info["url"]:
        return None
    key = info.get("api_key")
    return info["url"].rstrip("/"), key if isinstance(key, str) and key else None


def headers(api_key: str | None) -> dict[str, str]:
    """The request headers: the client name, and the key when LAN access is on."""
    sent = {"X-Scribe-Client": CLIENT_NAME, "Content-Type": "application/json"}
    if api_key:
        sent["Authorization"] = f"Bearer {api_key}"
    return sent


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
    """A failed reply in words: the gateway's `error.message`, else the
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
