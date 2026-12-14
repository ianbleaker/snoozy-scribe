"""Dictated clip → text: VAD gate, Whisper, then regex filters and vocabulary."""

from __future__ import annotations

import gc
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from snoozy_scribe import whisper_stubs  # noqa: F401  (must precede mlx_whisper)

import mlx.core as mx
import mlx_whisper
import numpy as np
from mlx_whisper.tokenizer import LANGUAGES
from mlx_whisper.transcribe import ModelHolder

from snoozy_scribe import audio_decode, silero
from snoozy_scribe.config import per_language, setting
from snoozy_scribe.dictation.cleanup import CleanupUnavailable
from snoozy_scribe.dictation.recorder import SAMPLE_RATE
from snoozy_scribe.models import dictation_models, resolve_model_path
from snoozy_scribe.server import stats
from snoozy_scribe.text_filters import (
    compile_hallucination_patterns,
    strip_hallucination_phrases,
    strip_inline_fillers,
)
from snoozy_scribe.vocabulary import apply_vocabulary, build_combined_prompt, merge_vocabularies

# Shorter clips are accidental taps, not speech.
MIN_CLIP_SECONDS = 0.3


def _initial_prompt(vocabs: list[dict], preamble: str) -> str | None:
    """The filler preamble, then the vocabulary terms; None when both are
    empty (mlx_whisper's own default for no prompt).

    Whisper copies the style of its initial prompt. A preamble with
    written-out disfluencies in the clip's language makes it transcribe
    fillers as "um"/"uh" (which strip_inline_fillers removes) instead of
    guessing real words like "a" or "I'm". It goes first so prompt
    truncation drops it before vocabulary terms.
    """
    parts = [p for p in (preamble, build_combined_prompt(vocabs, None)) if p]
    return " ".join(parts) or None


@dataclass
class PipelineSettings:
    whisper_model_dir: Path
    language: str | None
    hallucination_patterns: list[re.Pattern]
    # Language code → fillers stripped inline / Whisper prompt preamble
    # (config.per_language). A language with no entry gets neither.
    inline_fillers: dict[str, list[str]]
    filler_preambles: dict[str, str]
    vad_min_silence_ms: int
    vad_min_speech_ms: int


def load_settings(config: dict) -> PipelineSettings:
    """Build settings from the loaded config, downloading the Whisper model if needed."""
    return PipelineSettings(
        # Dictation's own model (Settings › Dictation), else the session one.
        whisper_model_dir=resolve_model_path(dictation_models(config)[0]),
        language=config.get("language"),
        hallucination_patterns=compile_hallucination_patterns(
            setting(config, "hallucination_phrases")
        ),
        inline_fillers=per_language(config, "inline_fillers"),
        filler_preambles=per_language(config, "filler_preambles"),
        vad_min_silence_ms=int(setting(config, "vad_min_silence_ms")),
        vad_min_speech_ms=int(setting(config, "vad_min_speech_ms")),
    )


def with_language(settings: PipelineSettings, language: str) -> PipelineSettings:
    """`settings` with Whisper's language overridden: `auto` detects it per
    clip, otherwise a Whisper language code. Raises ValueError for an unknown
    code."""
    if language == "auto":
        return replace(settings, language=None)
    if language not in LANGUAGES:
        raise ValueError(f"`language` must be `auto` or a Whisper language code such as `en` or `de`, not {language!r}.")
    return replace(settings, language=language)


_vad_model = None


def _has_speech(audio: np.ndarray, settings: PipelineSettings) -> bool:
    global _vad_model
    if _vad_model is None:
        _vad_model = silero.SileroVADSequence()
    return bool(
        silero.get_speech_timestamps(
            audio,
            _vad_model,
            min_silence_duration_ms=settings.vad_min_silence_ms,
            min_speech_duration_ms=settings.vad_min_speech_ms,
        )
    )


def warm_up(settings: PipelineSettings) -> None:
    """Load the Whisper weights and VAD model so the first dictation is fast."""
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
    _has_speech(silence, settings)
    mlx_whisper.transcribe(
        silence, path_or_hf_repo=str(settings.whisper_model_dir), verbose=None, language=settings.language
    )


def unload() -> None:
    """Free the Whisper weights and VAD model, returning their memory to the
    system. The next warm_up or transcribe_clip loads them again."""
    global _vad_model
    ModelHolder.model = None
    ModelHolder.model_path = None
    _vad_model = None
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    else:
        mx.metal.clear_cache()


def decode_audio_file(path: Path) -> np.ndarray:
    """Decode an audio file to the mono 16 kHz float32 array transcribe_clip
    takes. Raises InputError or RuntimeError when it can't be decoded."""
    return np.asarray(audio_decode.decode_mono16k(path), dtype=np.float32)


def transcribe_clip(audio: np.ndarray, vocabs: list[dict], settings: PipelineSettings) -> str:
    """Transcribe one dictated clip. `vocabs` is the selected parsed
    vocabularies in alphabetical order, which drives both the prompt and the
    merge. Returns `""` for a too-short or speechless clip."""
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < MIN_CLIP_SECONDS * SAMPLE_RATE:
        return ""
    # Whisper hallucinates "Thank you." on silence, so don't let it see any.
    if not _has_speech(audio, settings):
        return ""
    # Under auto-detect the language isn't known until Whisper has run, so
    # there is no preamble; the fillers follow the detected language.
    language = (settings.language or "").lower()
    preamble = settings.filler_preambles.get(language, "") if language else ""
    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=str(settings.whisper_model_dir),
        verbose=None,
        language=settings.language,
        initial_prompt=_initial_prompt(vocabs, preamble),
        condition_on_previous_text=False,
    )
    text = result["text"].strip()
    text, _ = strip_hallucination_phrases(text, settings.hallucination_patterns)
    fillers = settings.inline_fillers.get(language or (result.get("language") or "").lower(), [])
    text = strip_inline_fillers(text, fillers)
    return apply_vocabulary(text, merge_vocabularies(vocabs))


def transcribe_and_clean(
    audio: np.ndarray,
    vocabs: list[dict],
    settings: PipelineSettings,
    cleaner,
    app_context: str | None = None,
    *,
    client: str | None = None,
    remote: bool | None = None,
    on_cleanup_unavailable: Callable[[], None] | None = None,
) -> tuple[str, str, bool]:
    """Transcribe a clip, then clean it with `cleaner` (a dictation Cleaner;
    None skips cleanup). Returns (raw, clean, used_fallback); clean is raw
    when cleanup is skipped or there is no text. When the cleaner can't run
    (CleanupUnavailable), clean is raw with used_fallback set, and
    `on_cleanup_unavailable` is called.

    With `client`, the Whisper run (and the cleanup run, when there is one)
    go into the serving stats (#168): counts and timings only."""
    started = time.perf_counter()
    raw = transcribe_clip(audio, vocabs, settings)
    if client is not None:
        whisper = stats.model_label(settings.whisper_model_dir)
        _record(client, remote, "stt", whisper, started, audio_s=len(audio) / SAMPLE_RATE)
    if cleaner is None or not raw:
        return raw, raw, False
    started = time.perf_counter()
    try:
        clean, used_fallback = cleaner.clean(raw, list(merge_vocabularies(vocabs)), app_context)
    except CleanupUnavailable:
        if on_cleanup_unavailable is not None:
            on_cleanup_unavailable()
        return raw, raw, True
    if client is not None:
        figures = getattr(cleaner, "last_stats", None) or {}
        _record(
            client,
            remote,
            "cleanup",
            stats.model_label(getattr(cleaner, "model", "cleanup")),
            started,
            prompt_tokens=figures.get("prompt_tokens"),
            cached_tokens=figures.get("cached_tokens"),
            completion_tokens=figures.get("generation_tokens"),
            prefill_tok_s=figures.get("prompt_tps"),
            decode_tok_s=figures.get("generation_tps"),
        )
    return raw, clean, used_fallback


def _record(client: str, remote: bool | None, role: str, model: str, started: float, **figures) -> None:
    stats.record_safely(
        {
            "ts": time.time(),
            "client": client,
            "remote": remote,
            "role": role,
            "model": model,
            "endpoint": "dictation",
            "status": 200,
            "elapsed_s": round(time.perf_counter() - started, 3),
            **figures,
        }
    )
