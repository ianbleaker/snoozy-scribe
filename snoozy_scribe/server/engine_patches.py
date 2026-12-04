"""Runtime fixes to mlx_vlm.server, applied in the engine child before it starts.

Whisper's prompt: mlx_vlm.server passes a client's `prompt` form field on
under the first of `prompt`, `context` or `text` that the model's `generate`
declares, else as `context` when it takes **kwargs. Whisper (mlx_audio)
declares none of them and calls its prompt `initial_prompt`, so the prompt
lands in **kwargs as `context` and is ignored. The wrapper moves it to
`initial_prompt` for exactly that case; every other model's arguments are
left alone. It only forwards the client's own prompt and never adds one.

Each fix degrades to a printed warning (the child's output goes to the
engine log) if an mlx_vlm upgrade renames what it wraps, so the engine
always starts.
"""

from __future__ import annotations

import functools
import inspect
from types import ModuleType
from typing import Any, Callable

PROMPT_NAMES = ("prompt", "context", "text")


def _declared(fn: Callable) -> set[str]:
    """Parameter names `fn` declares by name (not **kwargs); empty if unknown."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return set()
    return {p.name for p in params if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)}


def forward_whisper_prompt(build: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Wrap mlx_vlm's `_build_stt_generate_kwargs(model, request, *, translate)`."""

    @functools.wraps(build)
    def wrapper(model: Any, request: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        result = build(model, request, *args, **kwargs)
        prompt = getattr(request, "prompt", None)
        if not prompt:
            return result
        declared = _declared(model.generate)
        if "initial_prompt" not in declared or declared & set(PROMPT_NAMES):
            return result
        result = dict(result)
        if result.get("context") == prompt:
            del result["context"]
        result.setdefault("initial_prompt", prompt)
        return result

    wrapper.__snoozy_patched__ = True  # type: ignore[attr-defined]
    return wrapper


def apply(audio: ModuleType | None = None) -> None:
    """Install the fixes into mlx_vlm.server.audio (or the module given, for tests)."""
    try:
        if audio is None:
            from mlx_vlm.server import audio
        build = audio._build_stt_generate_kwargs
    except (ImportError, AttributeError) as exc:
        print(f"engine: can't forward prompts to Whisper ({exc}); running unpatched", flush=True)
        return
    if getattr(build, "__snoozy_patched__", False):
        return
    audio._build_stt_generate_kwargs = forward_whisper_prompt(build)
