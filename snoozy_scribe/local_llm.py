"""The local mlx-lm instruct model shared by dictation and transcript cleanup.

Holds only the model-agnostic parts: loading, greedy generation, the word
similarity both guards use, and reading prompts (the user's override in
settings/prompts/ under the Application Support folder, else the built-in
default in snoozy_scribe/defaults/prompts/).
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
    """Holds an mlx-lm model in memory. Not thread-safe: run all calls
    (like all MLX work) on one thread."""

    def __init__(self, model_dir: Path) -> None:
        import mlx_lm

        self._mlx_lm = mlx_lm
        self.model_dir = Path(model_dir)
        self.model, self.tokenizer = mlx_lm.load(str(model_dir))
        # The last generate()'s counts and speeds (serving stats, #168), or None.
        self.last_stats: dict | None = None

    def generate(self, messages: list[dict], max_tokens: int) -> str:
        prompt = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            # Qwen3-style templates think by default; others ignore this.
            enable_thinking=False,
        )
        # No sampler means greedy decoding (temperature 0). The same loop as
        # mlx_lm.generate, keeping the last response's figures.
        self.last_stats = None
        text = ""
        response = None
        for response in self._mlx_lm.stream_generate(self.model, self.tokenizer, prompt, max_tokens=max_tokens):
            text += response.text
        if response is not None:
            self.last_stats = {
                "prompt_tokens": response.prompt_tokens,
                "generation_tokens": response.generation_tokens,
                "prompt_tps": response.prompt_tps,
                "generation_tps": response.generation_tps,
            }
        return _THINK_BLOCK.sub("", text).strip()

    def warm_up(self) -> None:
        self.generate([{"role": "user", "content": "hi"}], max_tokens=1)
