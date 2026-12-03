"""Whisper decoding of one track, region by region. The only transcription
module that imports mlx, mlx_whisper or tqdm."""

from __future__ import annotations

import contextlib
import importlib
import threading
from collections.abc import Callable
from pathlib import Path

from snoozy_scribe import whisper_stubs  # noqa: F401  (must precede mlx_whisper)

import mlx_whisper
import tqdm
from mlx_whisper.audio import HOP_LENGTH

from snoozy_scribe.audio_decode import SAMPLE_RATE, decode_mono16k
from snoozy_scribe.transcription.common import (
    COMPRESSION_RATIO_THRESHOLD,
    LOGPROB_THRESHOLD,
    Segment,
    TranscriptionCancelled,
)
from snoozy_scribe.transcription.partials import TrackPartial
from snoozy_scribe.transcription.repetition import collapse_duplicate_segments


def speech_frames(regions: list[float]) -> int:
    """Whisper mel-frame count Whisper will actually decode for these regions.

    Mirrors `transcribe_track`'s own sample-based slicing (seconds -> samples
    -> mel frames) so this estimate and mlx_whisper's reported frame count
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
    """Replaces the `tqdm` name mlx_whisper.transcribe's module sees."""

    def __init__(self, master: tqdm.tqdm):
        self._master = master

    def tqdm(self, *args: object, **kwargs: object) -> _ForwardingPbar:
        return _ForwardingPbar(self._master)


@contextlib.contextmanager
def _redirect_mlx_whisper_progress(master: tqdm.tqdm):
    transcribe_module = importlib.import_module("mlx_whisper.transcribe")
    original_tqdm = transcribe_module.tqdm
    transcribe_module.tqdm = _TqdmShim(master)
    try:
        yield
    finally:
        transcribe_module.tqdm = original_tqdm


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
    initial_prompt: str | None = None,
    language: str | None = None,
    compression_ratio_threshold: float = COMPRESSION_RATIO_THRESHOLD,
    logprob_threshold: float = LOGPROB_THRESHOLD,
    best_of: int | None = None,
    cancelled: threading.Event | None = None,
    resume: TrackPartial | None = None,
    checkpoint: Callable[[TrackPartial], None] | None = None,
) -> tuple[list[Segment], str | None]:
    """Transcribe one audio track into ((segment_start_offset, segment_end_offset,
    text, compression_ratio, avg_logprob) tuples, detected language).

    Issues one mlx_whisper.transcribe() call per VAD speech region (not one
    batched call for the whole track): mlx_whisper's own `clip_timestamps`
    handling never resets its internal `seek` pointer between clips, so a
    single batched call decodes straight through the silence between
    regions. A single-clip-per-call shape sidesteps that entirely.

    `language`, if given, is forced for every region's call instead of being
    auto-detected from the first region. Auto-detection runs Whisper's own
    language guess on whatever audio happens to be in that first region; a
    short, noisy, or ambiguous one (a grunt, a game sound effect) can guess
    wrong, and that wrong guess then gets pinned for the rest of the track,
    producing hallucinated non-English text throughout. Forcing a known
    language (e.g. "en" for an English-speaking group) skips that guess
    entirely.

    `compression_ratio_threshold` controls how eagerly mlx_whisper retries a
    region's decode at a higher temperature: a segment whose gzip
    compression ratio exceeds it is treated as a repetition failure and
    retried. Lowering it triggers more retries (slower, but catches more
    repetitive/garbled decodes); it also becomes the threshold `merge_tracks`
    uses to flag a segment for human review, since a segment still above it
    after retrying means every retry failed.

    `logprob_threshold` is the same idea for a different failure mode: a
    segment whose average per-token log-probability falls below it is a
    low-confidence decode and mlx_whisper retries it the same way. This
    catches garbled/wrong-language hallucinations that a high compression
    ratio misses — made-up words are high-entropy text, so they don't trip
    the ratio check even though the model had no real signal for them (e.g.
    forcing `language="en"` sets the decode's language token but doesn't
    constrain which tokens can come out, so a low-confidence region can
    still decode as other-script gibberish). `merge_tracks` flags on this
    the same way, for the same reason.

    `best_of` only affects those same retries: mlx_whisper's first decode
    attempt is always greedy (temperature 0), and `best_of` is silently
    disabled at temperature 0, so it has no effect unless a segment already
    failed and is being retried at a higher temperature. When it does apply,
    mlx_whisper samples `best_of` independent decodes at that temperature and
    keeps the one it ranks highest, instead of a single resample — mlx_whisper
    doesn't implement beam search (`beam_size` raises `NotImplementedError`),
    so this is the available way to spend extra compute on a hard segment.

    Each region's raw result is passed through `collapse_duplicate_segments()`
    before it's used for anything, since mlx_whisper can hallucinate a loop
    as several whole segments with identical text rather than one segment
    with repeated words inside it — the latter is what `collapse_repetition()`
    (used downstream in `merge_tracks()`) catches; this catches the former.

    `resume`, a track's saved progress from `load_track_partial()`, skips the
    regions it already covers, carrying over its segments, detected language
    and rolling prompt; the caller advances `progress` past those regions.
    `checkpoint`, if given, is called with the track's progress after every
    region, so the caller can save it and a crash or cancel mid-track only
    loses the region in flight.
    """
    # verbose=None (not mlx_whisper's default False) suppresses its own prints,
    # which would otherwise corrupt the live progress bar.
    if not speech_regions:
        return [], None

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

    with _redirect_mlx_whisper_progress(progress):
        regions = list(zip(speech_regions[::2], speech_regions[1::2]))
        for start, end in regions[regions_done:]:
            if cancelled is not None and cancelled.is_set():
                raise TranscriptionCancelled()
            region_audio = audio[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)]
            result = mlx_whisper.transcribe(
                region_audio,
                path_or_hf_repo=str(model_path),
                verbose=None,
                initial_prompt=prompt,
                language=language,
                compression_ratio_threshold=compression_ratio_threshold,
                logprob_threshold=logprob_threshold,
                best_of=best_of,
            )
            if language is None:
                language = result.get("language")
            region_segments = collapse_duplicate_segments(result["segments"])
            region_text = "".join(segment["text"] for segment in region_segments)
            prompt = ((initial_prompt or "") + " " + _tail_words(region_text)).strip()
            segments.extend(
                (
                    segment["start"] + start,
                    segment["end"] + start,
                    segment["text"],
                    segment["compression_ratio"],
                    segment["avg_logprob"],
                )
                for segment in region_segments
            )
            regions_done += 1
            if checkpoint is not None:
                checkpoint(TrackPartial(segments, language, regions_done, region_text))
    return segments, language
