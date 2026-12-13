"""Runtime fixes to mlx_vlm.server, applied in the engine child before it starts.

The STT prompt: mlx_vlm.server passes a client's `prompt` form field on
under the first of `prompt`, `context` or `text` that the model's `generate`
declares, else as `context` when it takes **kwargs. Models that bias through
another field (Whisper's `initial_prompt`, Qwen3-ASR's `system_prompt`)
declare none of them, so the prompt lands in **kwargs as `context` and is
ignored. mlx_audio gives most STT models a shared `hotwords` list that each
folds into its own prompt field, so the wrapper moves the prompt there as a
single item (`hotwords=[prompt]`). A Whisper build without `hotwords` gets it
as `initial_prompt` instead. Models that declare `prompt`, `context` or
`text` are left alone, and a model with no hook at all is logged once and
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


def forward_stt_prompt(build: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Wrap mlx_vlm's `_build_stt_generate_kwargs(model, request, *, translate)`."""
    warned: set[str] = set()

    @functools.wraps(build)
    def wrapper(model: Any, request: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        result = build(model, request, *args, **kwargs)
        prompt = getattr(request, "prompt", None)
        if not prompt:
            return result
        declared = _declared(model.generate)
        if declared & set(PROMPT_NAMES):
            return result
        if "hotwords" in declared:
            name, value = "hotwords", [prompt]
        elif "initial_prompt" in declared:
            name, value = "initial_prompt", prompt
        else:
            kind = type(model).__name__
            if kind not in warned:
                warned.add(kind)
                print(f"engine: {kind} takes no prompt; ignoring the client's", flush=True)
            return result
        result = dict(result)
        if result.get("context") == prompt:
            del result["context"]
        result.setdefault(name, value)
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
        print(f"engine: can't forward STT prompts ({exc}); running unpatched", flush=True)
        return
    if getattr(build, "__snoozy_patched__", False):
        return
    audio._build_stt_generate_kwargs = forward_stt_prompt(build)
