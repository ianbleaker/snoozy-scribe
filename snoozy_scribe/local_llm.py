"""The local instruct model shared by dictation and transcript cleanup.

The model runs in an engine child from the model server's pool (#196): one
LLM stack (mlx-vlm) and one owner of model memory. `LocalLLM` is a
chat-completions client to that engine. It reaches the engine through
`Pool.acquire` and posts to the engine itself, never through the gateway, so
the gateway's auth, origin guard and sampling defaults don't apply. The
engine caches prompt prefixes (#170), so a call sharing an earlier prompt's
start (the same system prompt, say) only computes the part that differs.

This module also holds the model-agnostic parts both cleanups use: the word
similarity their guards use and reading prompts (the user's override in
settings/prompts/ under the Application Support folder, else the built-in
default in snoozy_scribe/defaults/prompts/).
"""

from __future__ import annotations

import contextlib
import difflib
import logging
import re
from collections.abc import Iterator
from pathlib import Path

import httpx

from snoozy_scribe import model_catalog, paths


def default_cleanup_model() -> str:
    """One default for both cleanups (#199), by this Mac's RAM from the model
    catalog: gemma-4-e4b from 16 GB, Qwen3-4B below. gemma-4-e4b removes
    fillers where Qwen3-4B echoes transcript lines unchanged, and it applies
    dictation vocabulary better; Qwen3-4B is ~120 ms faster per dictation and
    fits small Macs. Read at call time, since RAM comes from sysctl."""
    return model_catalog.default_for(model_catalog.CLEANUP)

# Covers a cold engine start plus the model load.
REQUEST_TIMEOUT = 60.0

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_WORD = re.compile(r"[\w']+")

log = logging.getLogger(__name__)
# Resolved prompt paths already logged, so each is logged once per process.
_logged_prompts: set[Path] = set()


def _words(text: str) -> list[str]:
    # Punctuation is ignored: adding it is the model's job, not a sign of drift.
    return _WORD.findall(text.lower())


def word_similarity(a: str, b: str) -> float:
    """Similarity (0-1) of the two texts' word sequences, ignoring case and punctuation."""
    return difflib.SequenceMatcher(None, _words(a), _words(b), autojunk=False).ratio()


def max_tokens_for(text: str) -> int:
    """A reply cap for a light edit of `text`: about twice its tokens (at ~4
    characters a token) plus slack. It only stops a runaway reply; the
    guards catch drift."""
    return len(text) // 2 + 64


def _is_override(path: Path) -> bool:
    return path.parent == paths.PROMPTS_DIR


def load_prompt(name: str) -> str:
    """Read prompt `name`: the user's override if there is one, else the built-in.

    Read on every call, so edits apply without a restart.
    """
    path = paths.prompt_path(name)
    if not path.exists():
        raise FileNotFoundError(f"prompt file not found: {path}")
    if path not in _logged_prompts:
        _logged_prompts.add(path)
        log.info("using %s prompt %s", "override" if _is_override(path) else "default", path)
    return path.read_text().strip()


def prompt_source(name: str) -> str:
    """Which prompt `name` would be used, for transcript frontmatter.

    Never an absolute path, since transcripts get shared.
    """
    if _is_override(paths.prompt_path(name)):
        return f"settings/prompts/{name}.md"
    return f"built-in {name}.md"


def stats_from_reply(reply: dict) -> dict:
    """The serving-stats figures (#168) of an mlx_vlm chat reply. A figure
    the reply lacks is None, never 0."""
    usage = reply.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    timings = reply.get("timings") or {}
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": details.get("cached_tokens"),
        "generation_tokens": usage.get("completion_tokens"),
        "prompt_tps": timings.get("prompt_per_second"),
        "generation_tps": timings.get("predicted_per_second"),
    }


class LocalLLM:
    """Greedy chat completions from `model` (a repo id or local path) on an
    engine in `pool`. Thread-safe. `transport` replaces httpx's (tests)."""

    def __init__(
        self,
        pool,
        model: str,
        transport: httpx.BaseTransport | None = None,
        timeout: float = REQUEST_TIMEOUT,
    ) -> None:
        self.pool = pool
        self.model = model
        self._client = httpx.Client(transport=transport, timeout=timeout)
        # The last generate()'s counts and speeds (serving stats, #168), or None.
        self.last_stats: dict | None = None

    @classmethod
    @contextlib.contextmanager
    def standalone(cls, model: str, **kwargs) -> Iterator[LocalLLM]:
        """A client on a private pool with no gateway, for callers outside
        the app (the CLI tools); its engine stops on exit."""
        from snoozy_scribe.server.pool import Pool

        pool = Pool()
        llm = cls(pool, model, **kwargs)
        try:
            yield llm
        finally:
            llm.close()
            pool.shutdown()

    @classmethod
    @contextlib.contextmanager
    def shared(cls, model: str, path: Path | None = None, **kwargs) -> Iterator[LocalLLM]:
        """A client on the running app's engines through its lease socket
        (#238), else on a private pool whose engine stops on exit. `path`
        defaults to the app's socket."""
        from snoozy_scribe.server.lease_socket import SOCKET_PATH, SharedPool

        pool = SharedPool(path or SOCKET_PATH)
        llm = cls(pool, model, **kwargs)
        try:
            yield llm
        finally:
            llm.close()
            pool.shutdown()

    def close(self) -> None:
        self._client.close()

    def generate(self, messages: list[dict], max_tokens: int) -> str:
        """The reply to `messages`, with any think block stripped. Raises
        PoolError, EngineStartError or httpx.HTTPError (a non-2xx reply
        included)."""
        from snoozy_scribe.server.pool import SCRIBE, SCRIBE_CLEANUP

        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            # Qwen3-style templates think by default; others ignore this.
            "enable_thinking": False,
            "stream": False,
        }
        self.last_stats = None
        lease = self.pool.acquire(self.model, SCRIBE_CLEANUP, SCRIBE)
        try:
            try:
                response = self._client.post(f"{lease.base_url}/v1/chat/completions", json=body)
            except httpx.HTTPError:
                lease.load_done(False)
                raise
            lease.load_done(response.status_code < 400)
            response.raise_for_status()
            reply = response.json()
        finally:
            lease.release()
        self.last_stats = stats_from_reply(reply)
        choices = reply.get("choices") or [{}]
        text = (choices[0].get("message") or {}).get("content") or ""
        return _THINK_BLOCK.sub("", text).strip()

    def warm_up(self) -> None:
        self.generate([{"role": "user", "content": "hi"}], max_tokens=1)
