"""Speech detection (Silero VAD) and the loudness envelope bleed dedup uses."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from snoozy_scribe import silero
from snoozy_scribe.audio_decode import SAMPLE_RATE, decode_mono16k


_vad_model = None


# 10ms frames at SAMPLE_RATE; dedup_bleed() converts seconds to frame
# indices as `int(seconds * 100)`.
ENVELOPE_FRAME_SAMPLES = 160


def compute_envelope(wav: np.ndarray) -> np.ndarray:
    """Linear RMS per 10ms frame of `wav`, as float32; trailing partial frame dropped."""
    frame_count = len(wav) // ENVELOPE_FRAME_SAMPLES
    frames = wav[: frame_count * ENVELOPE_FRAME_SAMPLES].reshape(frame_count, ENVELOPE_FRAME_SAMPLES)
    # einsum avoids materialising frames**2, which would double peak memory
    # on a multi-hour track.
    mean_square = np.einsum("ij,ij->i", frames, frames) / ENVELOPE_FRAME_SAMPLES
    return np.sqrt(mean_square).astype(np.float32)


def detect_speech_regions(
    audio_path: Path,
    min_silence_ms: int,
    min_speech_ms: int = 250,
    progress_callback: Callable[[float], None] | None = None,
) -> tuple[list[float], float, np.ndarray]:
    """Return (flat [start1, end1, start2, end2, ...] speech regions, raw duration, envelope).

    Regions and duration are in seconds; `envelope` is `compute_envelope()`
    of the same decoded audio, used by `dedup_bleed()`.

    `min_silence_ms` sets how long a pause must be before it splits speech
    into separate regions; the default (800ms) overrides Silero's own 100ms.

    `min_speech_ms` drops detected speech regions shorter than this (coughs,
    breath, mic pops) before they reach Whisper; defaults to Silero's own
    250ms default.
    """
    global _vad_model
    if _vad_model is None:
        _vad_model = silero.SileroVADSequence()

    wav = decode_mono16k(audio_path)
    timestamps = silero.get_speech_timestamps(
        wav,
        _vad_model,
        min_silence_duration_ms=min_silence_ms,
        min_speech_duration_ms=min_speech_ms,
        progress_callback=progress_callback,
    )

    regions: list[float] = []
    for entry in timestamps:
        regions.append(entry["start"])
        regions.append(entry["end"])
    duration = len(wav) / SAMPLE_RATE
    return regions, duration, compute_envelope(wav)


def speech_seconds(regions: list[float]) -> float:
    """Sum of region durations in a flat [start1, end1, start2, end2, ...] list."""
    return sum(end - start for start, end in zip(regions[::2], regions[1::2]))
