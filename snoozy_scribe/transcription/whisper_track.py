"""Whisper decoding of one track, region by region, with mlx-audio's Whisper
in-process. The only transcription module that imports mlx, mlx_audio or
tqdm."""

from __future__ import annotations

import contextlib
import importlib
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import tqdm
from mlx_audio.stt.models.whisper.audio import HOP_LENGTH

from snoozy_scribe.audio_decode import SAMPLE_RATE, decode_mono16k
from snoozy_scribe.transcription.common import Segment, TranscriptionCancelled, TranscriptionError
from snoozy_scribe.transcription.partials import TrackPartial
from snoozy_scribe.transcription.repetition import (
    collapse_duplicate_segments,
    collapse_retry_exhausted,
    is_retry_exhausted,
)
from snoozy_scribe.transcription.settings import DecodeParams


def speech_frames(regions: list[float]) -> int:
    """Whisper mel-frame count Whisper will actually decode for these regions.

    Mirrors `transcribe_track`'s own sample-based slicing (seconds -> samples
    -> mel frames) so this estimate and Whisper's reported frame count
    for each region agree exactly.
    """
    samples = [round(ts * SAMPLE_RATE) for ts in regions]
    return sum(
        (end - start) // HOP_LENGTH for start, end in zip(samples[::2], samples[1::2])
    )


class _ForwardingPbar:
    """Stand-in for `tqdm.tqdm` that forwards `.update()` calls to a shared bar."""

    def __init__(self, master: tqdm.tqdm):
        self._master = master

    def update(self, n: int = 1) -> None:
        self._master.update(min(n, self._master.total - self._master.n))

    def __enter__(self) -> "_ForwardingPbar":
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False


class _TqdmShim:
    """Replaces the `tqdm` name mlx-audio's Whisper module sees."""

    def __init__(self, master: tqdm.tqdm):
        self._master = master

    def tqdm(self, *args: object, **kwargs: object) -> _ForwardingPbar:
        return _ForwardingPbar(self._master)


@contextlib.contextmanager
def _redirect_whisper_progress(master: tqdm.tqdm):
    transcribe_module = importlib.import_module("mlx_audio.stt.models.whisper.whisper")
    original_tqdm = transcribe_module.tqdm
    transcribe_module.tqdm = _TqdmShim(master)
    try:
        yield
    finally:
        transcribe_module.tqdm = original_tqdm


# Decode in float32, not mlx-audio's float16 default (#217). On Chapter 3's
# raw output, float32 left Whisper failing (retries exhausted, loops or
# other-script text) in 26 of 417 VAD regions, against 30 in float16 and 39
# with the earlier MLX Whisper package, and agreed with both on clean speech
# to within ~1.5% of words, at about the earlier package's speed.
# _load_model casts; decoding passes fp16=False.

# Whisper's temperature ladder, capped at 0.8 instead of its default 1.0 (#218).
# On Chapter 3 every t=1.0 segment still failed the thresholds, while t=0.8
# rescued a real sentence; each t=1.0 attempt costs a full decode of a window
# that ends up flagged anyway. Not 0.6, which would lose that sentence.
TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8)

# The loaded model, keyed by its folder: one load per run, shared by its tracks.
_MODEL: tuple[Path, Any] | None = None


def check_model_layout(model_repo: str, model_path: Path) -> None:
    """Raise TranscriptionError when `model_path` holds a Whisper checkpoint in
    the older MLX Whisper layout (no preprocessor_config.json), which mlx-audio can't
    load; its own error ("Processor not found") isn't actionable."""
    try:
        config = json.loads((model_path / "config.json").read_text())
    except (OSError, ValueError):
        return
    if isinstance(config, dict) and config.get("model_type") == "whisper" and not (
        model_path / "preprocessor_config.json"
    ).exists():
        raise TranscriptionError(
            f"{model_repo} is in the older MLX Whisper layout, which isn't supported; pick a model in "
            "Settings › Transcription (e.g. mlx-community/whisper-large-v3-turbo-asr-fp16)."
        )


def _load_model(model_path: Path):
    """mlx-audio's Whisper for `model_path`, loaded once per run and cast to
    float32 (see above)."""
    global _MODEL
    if _MODEL is None or _MODEL[0] != model_path:
        import mlx.core as mx
        from mlx_audio.stt.utils import load

        model = load(str(model_path))
        # set_dtype casts floating-point arrays only, so quantized weights stay
        # packed. The encoder's sinusoidal positions aren't a parameter.
        model.set_dtype(mx.float32)
        model.dtype = mx.float32
        model.encoder._positional_embedding = model.encoder._positional_embedding.astype(mx.float32)
        _MODEL = (model_path, model)
    return _MODEL[1]


def _tail_words(text: str, max_chars: int = 200) -> str:
    """Return the last `max_chars` characters of `text`, trimmed to a word boundary."""
    tail = text[-max_chars:]
    if len(tail) == len(text):
        return tail
    return tail.split(" ", 1)[-1] if " " in tail else tail


def transcribe_track(
    audio_path: Path,
    model_path: Path,
    speech_regions: list[float],
    progress: tqdm.tqdm,
    decode: DecodeParams,
    cancelled: threading.Event | None = None,
    resume: TrackPartial | None = None,
    checkpoint: Callable[[TrackPartial], None] | None = None,
) -> tuple[list[Segment], str | None]:
    """Transcribe one audio track into ((segment_start_offset, segment_end_offset,
    text, compression_ratio, avg_logprob, words) tuples, detected language).
    `words` holds `(start, end, word, probability)` offsets when
    `decode.word_timestamps` is set, else it's empty.

    Issues one Whisper `generate()` call per VAD speech region (not one
    batched call for the whole track): Whisper's own `clip_timestamps`
    handling (mlx-audio's port of the original Whisper `transcribe`) never resets
    its internal `seek` pointer between clips, so a single batched call
    decodes straight through the silence between regions. A
    single-clip-per-call shape sidesteps that entirely.

    `decode.language`, if set, is forced for every region's call instead of being
    auto-detected from the first region. Auto-detection runs Whisper's own
    language guess on whatever audio happens to be in that first region; a
    short, noisy, or ambiguous one (a grunt, a game sound effect) can guess
    wrong, and that wrong guess then gets pinned for the rest of the track,
    producing hallucinated non-English text throughout. Forcing a known
    language (e.g. "en" for an English-speaking group) skips that guess
    entirely.

    `decode.compression_ratio_threshold` controls how eagerly Whisper retries a
    region's decode at a higher temperature: a segment whose gzip
    compression ratio exceeds it is treated as a repetition failure and
    retried. Lowering it triggers more retries (slower, but catches more
    repetitive/garbled decodes); it also becomes the threshold `merge_tracks`
    uses to flag a segment for human review, since a segment still above it
    after retrying means every retry failed.

    `decode.logprob_threshold` is the same idea for a different failure mode: a
    segment whose average per-token log-probability falls below it is a
    low-confidence decode and Whisper retries it the same way. This
    catches garbled/wrong-language hallucinations that a high compression
    ratio misses — made-up words are high-entropy text, so they don't trip
    the ratio check even though the model had no real signal for them (e.g.
    forcing `language="en"` sets the decode's language token but doesn't
    constrain which tokens can come out, so a low-confidence region can
    still decode as other-script gibberish). `merge_tracks` flags on this
    the same way, for the same reason.

    `decode.best_of` only affects those same retries: Whisper's first decode
    attempt is always greedy (temperature 0), and `best_of` is silently
    disabled at temperature 0, so it has no effect unless a segment already
    failed and is being retried at a higher temperature. When it does apply,
    Whisper samples `best_of` independent decodes at that temperature and
    keeps the one it ranks highest, instead of a single resample — Whisper
    doesn't implement beam search (`beam_size` raises `NotImplementedError`),
    so this is the available way to spend extra compute on a hard segment.

    Each region's raw result is passed through `collapse_duplicate_segments()`
    before it's used for anything, since Whisper can hallucinate a loop
    as several whole segments with identical text rather than one segment
    with repeated words inside it — the latter is what `collapse_repetition()`
    (used downstream in `merge_tracks()`) catches; this catches the former.

    The temperature ladder stops at 0.8 (`TEMPERATURES`), not Whisper's 1.0.
    A segment still failing a threshold at that last temperature is
    retry-exhausted: Whisper gave up and kept its last sample, which with
    mlx-audio is varied low-confidence text over the whole decode window.
    `collapse_retry_exhausted()` turns each run of them into one segment, so
    `merge_tracks()` flags one line per failed window instead of one per
    segment, and their text stays out of the rolling prompt: the next region
    is conditioned on the region's other segments only, or on the initial
    prompt alone when every segment failed (#218).

    `resume`, a track's saved progress from `load_track_partial()`, skips the
    regions it already covers, carrying over its segments, detected language
    and rolling prompt; the caller advances `progress` past those regions.
    `checkpoint`, if given, is called with the track's progress after every
    region, so the caller can save it and a crash or cancel mid-track only
    loses the region in flight.
    """
    # verbose=None suppresses Whisper's own prints, which would otherwise
    # corrupt the live progress bar.
    if not speech_regions:
        return [], None

    initial_prompt = decode.initial_prompt
    language = decode.language
    segments: list[Segment] = []
    prompt = initial_prompt
    regions_done = 0
    if resume is not None:
        segments = list(resume.segments)
        language = language or resume.language
        regions_done = resume.regions_done
        if regions_done:
            prompt = ((initial_prompt or "") + " " + _tail_words(resume.last_region_text)).strip()

    audio = decode_mono16k(audio_path)
    model = _load_model(model_path)
    options = {"fp16": False}
    if decode.best_of is not None:
        options["best_of"] = decode.best_of

    with _redirect_whisper_progress(progress):
        regions = list(zip(speech_regions[::2], speech_regions[1::2]))
        for start, end in regions[regions_done:]:
            if cancelled is not None and cancelled.is_set():
                raise TranscriptionCancelled()
            region_audio = audio[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)]
            result = model.generate(
                region_audio,
                verbose=None,
                initial_prompt=prompt,
                language=language,
                compression_ratio_threshold=decode.compression_ratio_threshold,
                logprob_threshold=decode.logprob_threshold,
                temperature=TEMPERATURES,
                word_timestamps=decode.word_timestamps,
                **options,
            )
            if language is None:
                language = result.language
            region_segments = collapse_duplicate_segments(result.segments)
            thresholds = (TEMPERATURES[-1], decode.compression_ratio_threshold, decode.logprob_threshold)
            region_text = "".join(
                segment["text"] for segment in region_segments if not is_retry_exhausted(segment, *thresholds)
            )
            region_segments = collapse_retry_exhausted(region_segments, *thresholds)
            prompt = ((initial_prompt or "") + " " + _tail_words(region_text)).strip()
            segments.extend(
                (
                    segment["start"] + start,
                    segment["end"] + start,
                    segment["text"],
                    segment["compression_ratio"],
                    segment["avg_logprob"],
                    tuple(
                        (word["start"] + start, word["end"] + start, word["word"], word["probability"])
                        for word in segment.get("words") or []
                    ),
                )
                for segment in region_segments
            )
            regions_done += 1
            if checkpoint is not None:
                checkpoint(TrackPartial(segments, language, regions_done, region_text))
    return segments, language
