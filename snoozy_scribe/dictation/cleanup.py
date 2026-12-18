"""LLM cleanup of dictated text, with a guard against the model answering it.

The system prompt is the user's settings/prompts/dictation-cleanup.md override
if there is one, else the built-in default (see local_llm.load_prompt). It's
read on every call, so edits apply without restarting the app.

A small instruct model sometimes *responds* to a dictated question instead of
cleaning it up. The guard falls back to the regex-cleaned raw text whenever
the output looks like it isn't a light edit of the input.

The model runs on an engine child in the model server's pool (#196). When it
can't (the engine won't start or the call fails), `clean` raises
CleanupUnavailable and the caller keeps the raw text.
"""

from __future__ import annotations

import logging
import shutil
import subprocess

import httpx

from snoozy_scribe import paths

# DEFAULT_DICTATION_CLEANUP_MODEL is re-exported for scripts/cleanup_latency.py.
from snoozy_scribe.local_llm import (
    DEFAULT_DICTATION_CLEANUP_MODEL,
    LocalLLM,
    _words,
    load_prompt,
    max_tokens_for,
    word_similarity,
)
from snoozy_scribe.server.engine import EngineStartError
from snoozy_scribe.server.pool import PoolError

log = logging.getLogger(__name__)


class CleanupUnavailable(Exception):
    """The cleanup model couldn't run (its engine or the call failed)."""


def guard_fails(raw: str, cleaned: str) -> bool:
    """True if `cleaned` doesn't look like a cleanup of `raw`."""
    if cleaned == "EMPTY":
        return len(_words(raw)) >= 3
    if len(cleaned) > 1.5 * len(raw) + 40:
        return True
    return word_similarity(raw, cleaned) < 0.5


def build_user_message(raw: str, terms: list[str], app_context: str | None) -> str:
    lines = []
    if terms:
        lines.append(f"Preferred spellings for names and terms: {', '.join(terms)}.")
    if app_context:
        lines.append(app_context)
    lines += ["<<<TRANSCRIPT", raw, "TRANSCRIPT"]
    return "\n".join(lines)


def warm_up_messages() -> list[dict]:
    """What a cleanup warm-up sends: the system prompt every cleanup opens
    with, so the engine caches its prefix and the first dictation skips it.
    Also the pool's warm-up for a pinned or restarted cleanup engine (#201)."""
    return [{"role": "system", "content": load_prompt("dictation-cleanup")}, {"role": "user", "content": "hi"}]


class Cleaner(LocalLLM):
    """The dictation cleanup model, on a pool engine."""

    def _generate(self, messages: list[dict], max_tokens: int) -> str:
        try:
            return self.generate(messages, max_tokens)
        except (PoolError, EngineStartError, httpx.HTTPError) as e:
            log.warning("cleanup unavailable: %s", getattr(e, "message", None) or e)
            raise CleanupUnavailable(str(e)) from e

    def warm_up(self) -> None:
        """Send the cleanup system prompt, so the engine caches its prefix
        and the first dictation skips it. A failure is logged: dictation
        still runs, pasting raw text."""
        try:
            self._generate(warm_up_messages(), max_tokens=1)
        except CleanupUnavailable:
            pass

    def clean(self, raw: str, terms: list[str], app_context: str | None = None) -> tuple[str, bool]:
        """Return (text, used_fallback). `raw` is the regex-cleaned transcript.
        Raises CleanupUnavailable."""
        if not raw.strip():
            return "", False
        messages = [
            {"role": "system", "content": load_prompt("dictation-cleanup")},
            {"role": "user", "content": build_user_message(raw, terms, app_context)},
        ]
        cleaned = self._generate(messages, max_tokens_for(raw))
        if guard_fails(raw, cleaned):
            return raw, True
        if cleaned == "EMPTY":
            return "", False
        return cleaned, False


def open_prompt_override(name: str = "dictation-cleanup.md") -> None:
    """Open the user's copy of a cleanup prompt in the default editor. The
    first edit copies the built-in prompt; from then on the copy overrides it."""
    override = paths.PROMPTS_DIR / name
    if not override.exists():
        override.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(paths.DEFAULTS_DIR / "prompts" / name, override)
    subprocess.run(["open", str(override)], check=False)
