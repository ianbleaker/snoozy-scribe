"""Run settings resolved from the command line and config, and their parsers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from snoozy_scribe.transcription.common import TranscriptionError


@dataclass(frozen=True)
class DecodeParams:
    """The Whisper decode options a run passes to every region's decode.

    They also key the partial cache, since saved segments only hold for the
    options that produced them.
    """

    language: str | None
    initial_prompt: str
    compression_ratio_threshold: float
    logprob_threshold: float
    best_of: int | None
    # Whisper word-level timings; on only when a timed output is requested,
    # since they add alignment compute and can shift segment boundaries.
    word_timestamps: bool = False


def _parse_hms(value: str) -> float:
    """Parse an `HH:MM:SS` string into seconds."""
    parts = value.split(":")
    if len(parts) != 3:
        raise ValueError(f"expected HH:MM:SS, got {value!r}")
    try:
        hours, minutes, seconds = (float(part) for part in parts)
    except ValueError as e:
        raise ValueError(f"expected HH:MM:SS, got {value!r}") from e
    return hours * 3600 + minutes * 60 + seconds


def parse_shared_mic(value: str) -> tuple[str, float, float, str]:
    """Parse `USERNAME@START[-END]=NAME1,NAME2[,...]` from `--shared-mic`.

    Returns `(username, start_s, end_s, label)`, where `end_s` is infinite
    when END is omitted and `label` is the names joined with `/`.
    """
    if "@" not in value or "=" not in value:
        raise TranscriptionError(f"--shared-mic {value!r} must look like USERNAME@START[-END]=NAME1,NAME2")
    username, _, rest = value.partition("@")
    span, _, names_part = rest.partition("=")
    names = [name.strip() for name in names_part.split(",")]
    if not username.strip() or len(names) < 2 or not all(names):
        raise TranscriptionError(f"--shared-mic {value!r} needs a track name and at least two non-empty names")
    start_text, _, end_text = span.partition("-")
    try:
        start_s = _parse_hms(start_text)
        end_s = _parse_hms(end_text) if end_text else float("inf")
    except ValueError as e:
        raise TranscriptionError(f"invalid --shared-mic time in {value!r}: {e}") from e
    if end_s <= start_s:
        raise TranscriptionError(f"--shared-mic {value!r} ends before it starts")
    return username.strip(), start_s, end_s, "/".join(names)


TIMED_OUTPUT_FORMATS = ("json", "srt", "vtt")


def parse_output_formats(value: str | list[str]) -> tuple[str, ...]:
    """Parse `--output-format` or config `output_formats` into the timed
    formats to write, in `json, srt, vtt` order.

    A string is comma-split; `all` means every format; `md` is accepted and
    ignored, since the Markdown is always written.
    """
    entries = value.split(",") if isinstance(value, str) else value
    wanted: set[str] = set()
    for entry in entries:
        name = str(entry).strip().lower()
        if name == "all":
            wanted.update(TIMED_OUTPUT_FORMATS)
        elif name in TIMED_OUTPUT_FORMATS:
            wanted.add(name)
        elif name not in ("md", ""):
            allowed = ", ".join((*TIMED_OUTPUT_FORMATS, "all", "md"))
            raise ValueError(f"unknown output format {entry!r} (allowed: {allowed})")
    return tuple(name for name in TIMED_OUTPUT_FORMATS if name in wanted)


def _config_number(config: dict, key: str, default: float) -> float:
    """Read a numeric config key, raising a clear error if it isn't a number."""
    value = config.get(key, default)
    # bool is an int subclass, but `merge_gap_ms: true` is a typo, not 1.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TranscriptionError(f"config `{key}` must be a number, got {value!r}")
    return value


@dataclass
class RunSettings:
    """Everything main() resolves from args and config before the input."""

    model_repo: str
    decode: DecodeParams
    input_dir: Path
    # Where transcript files go: --output-dir if given, else config output_dir.
    transcript_dir: Path
    partial_max_age_days: float
    speaker_map: dict[str, str]
    vad_min_silence_ms: float
    vad_min_speech_ms: float
    merge_gap_ms: float
    timestamp_format: str
    line_format: str
    filler_words: list[str]
    backchannel_phrases: list[str]
    collapse_laughter: bool
    laughter_run_gap_ms: float
    hallucination_patterns: list
    show_inaudible_placeholders: bool
    show_bleed_markers: bool
    bleed_thresholds: dict[str, float]
    timestamp_mode: str
    vocabulary: dict
    windowed: bool
    window_start_arg: float | None
    window_end_arg: float | None
    test_seconds: int | None
    shared_mic_specs: list[tuple[str, float, float, str]]
    fresh: bool
    verbose: bool
    output_name: str | None
    keep_zip: bool
    # Timed files to write besides the Markdown (`parse_output_formats`).
    output_formats: tuple[str, ...]
    # caption_max_line_chars, caption_max_lines, caption_max_duration_ms,
    # caption_min_duration_ms.
    caption_rules: dict[str, int]
