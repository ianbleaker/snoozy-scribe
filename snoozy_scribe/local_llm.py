"""The local mlx-lm instruct model shared by dictation and transcript cleanup.

Holds only the model-agnostic parts: loading, greedy generation, the word
similarity both guards use, and reading prompts (the user's override in
settings/prompts/ under the Application Support folder, else the built-in
default in snoozy_scribe/defaults/prompts/). Each model instance caches the
KV state of its last prompt, so a call sharing that prompt's start (the same
system prompt, say) only computes the part that differs.
"""

from __future__ import annotations

import difflib
import logging
import re
from pathlib import Path

from snoozy_scribe import paths

DEFAULT_CLEANUP_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"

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


class LocalLLM:
    """Holds an mlx-lm model in memory, plus the KV cache of its last prompt
    (one entry, freed with the instance). Not thread-safe: run all calls
    (like all MLX work) on one thread."""

    def __init__(self, model_dir: Path) -> None:
        import mlx_lm
        from mlx_lm.models import cache as cache_module

        self._mlx_lm = mlx_lm
        self._cache_module = cache_module
        self.model_dir = Path(model_dir)
        self.model, self.tokenizer = mlx_lm.load(str(model_dir))
        # One entry: a model's KV cache for a ~600-token prompt is ~100 MB.
        # Keyed by prompt tokens, so a changed prompt, vocabulary or app
        # context just shortens the shared prefix: nothing to invalidate.
        self._prompt_cache = cache_module.LRUPromptCache(max_size=1)
        self._logged_no_cache = False
        # The last generate()'s counts and speeds (serving stats, #168), or None.
        self.last_stats: dict | None = None

    def generate(self, messages: list[dict], max_tokens: int) -> str:
        cache_module = self._cache_module
        prompt = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            # Qwen3-style templates think by default; others ignore this.
            enable_thinking=False,
        )
        # Encoded the way stream_generate encodes a string, since the cache is
        # keyed by tokens.
        bos = self.tokenizer.bos_token
        tokens = self.tokenizer.encode(prompt, add_special_tokens=bos is None or not prompt.startswith(bos))
        key = str(self.model_dir)
        cache, rest = self._prompt_cache.fetch_nearest_cache(key, tokens)
        if cache is not None and not rest:
            # An exact repeat: stream_generate needs at least one token to feed.
            if cache_module.can_trim_prompt_cache(cache):
                cache_module.trim_prompt_cache(cache, 1)
                rest = tokens[-1:]
            else:
                cache = None
        if cache is None:
            cache = cache_module.make_prompt_cache(self.model)
            rest = tokens
        # No sampler means greedy decoding (temperature 0). The same loop as
        # mlx_lm.generate, keeping the last response's figures.
        self.last_stats = None
        text = ""
        response = None
        for response in self._mlx_lm.stream_generate(
            self.model, self.tokenizer, rest, max_tokens=max_tokens, prompt_cache=cache
        ):
            text += response.text
        if cache_module.can_trim_prompt_cache(cache):
            # Keep the prompt only: no caller continues from the reply, and
            # this keeps the stored key and the cache's length equal.
            excess = cache[0].offset - len(tokens)
            if excess > 0:
                cache_module.trim_prompt_cache(cache, excess)
            self._prompt_cache.insert_cache(key, tokens, cache)
        elif not self._logged_no_cache:
            self._logged_no_cache = True
            log.info("prompt caching is off for %s: its cache can't be trimmed", self.model_dir.name)
        if response is not None:
            self.last_stats = {
                # The whole prompt; prompt_tps covers only the computed part.
                "prompt_tokens": len(tokens),
                "cached_tokens": len(tokens) - len(rest),
                "generation_tokens": response.generation_tokens,
                "prompt_tps": response.prompt_tps,
                "generation_tps": response.generation_tps,
            }
        return _THINK_BLOCK.sub("", text).strip()

    def warm_up(self) -> None:
        self.generate([{"role": "user", "content": "hi"}], max_tokens=1)
