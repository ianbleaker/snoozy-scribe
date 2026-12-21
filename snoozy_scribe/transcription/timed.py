"""Timed outputs: word timings re-matched to cleaned text, caption cues, and
the timed JSON, SRT and WebVTT writers.

Stdlib only, so it can be unit-tested without mlx.
"""

from __future__ import annotations

import difflib
import json
import string
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from snoozy_scribe.transcription.common import Word

# Stripped from both ends of a token before comparing, so "okay" matches "Okay.".
_TOKEN_PUNCTUATION = string.punctuation + "“”‘’«»…–—"


class TimedSegment(NamedTuple):
    """One Whisper segment that reached the transcript as real speech, with
    its cleaned text and words re-matched to it (see `merge_tracks`)."""

    start: float
    end: float
    speaker: str
    text: str
    avg_logprob: float
    compression_ratio: float
    words: list[Word]


def _token_key(token: str) -> str:
    return token.strip(_TOKEN_PUNCTUATION).lower() or token.lower()


def align_words(text: str, words: Sequence[Word], segment_start: float) -> list[Word]:
    """Rebuild a segment's word list to match its final `text`.

    Vocabulary replacement, hallucination stripping and repetition collapse
    change a segment's text after Whisper timed its words, so each token of
    `text` is matched back to Whisper's words with `difflib`: a matched
    token keeps its word's timing and probability; a replaced span shares
    the span's time evenly, at its mean probability; a token with no match
    is zero-length at the previous word's end (`segment_start` when it's
    first) with probability `None`; unmatched Whisper words are dropped.
    Every returned word is `" " + token`, so the words join back to `text`.
    """
    final = text.split()
    raw: list[tuple[str, Word]] = [
        (_token_key(token), word) for word in words for token in word[2].split()
    ]
    matcher = difflib.SequenceMatcher(
        None, [key for key, _ in raw], [_token_key(token) for token in final], autojunk=False
    )
    aligned: list[Word] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for (_, (start, end, _, probability)), token in zip(raw[i1:i2], final[j1:j2]):
                aligned.append((start, end, " " + token, probability))
        elif tag == "replace":
            span = [word for _, word in raw[i1:i2]]
            span_start, span_end = span[0][0], span[-1][1]
            probability = sum(word[3] for word in span) / len(span)
            step = (span_end - span_start) / (j2 - j1)
            for index, token in enumerate(final[j1:j2]):
                start = span_start + index * step
                aligned.append((start, start + step, " " + token, probability))
        elif tag == "insert":
            for token in final[j1:j2]:
                at = aligned[-1][1] if aligned else segment_start
                aligned.append((at, at, " " + token, None))
    return aligned


class Cue(NamedTuple):
    """One caption cue: a speaker's words on screen from `start` to `end`."""

    start: float
    end: float
    speaker: str
    lines: list[str]


# Stripped before checking a word for sentence-ending punctuation.
_CLOSING_MARKS = "\"'”’)]}»"


def _ends_sentence(token: str) -> bool:
    return token.rstrip(_CLOSING_MARKS).endswith((".", "?", "!"))


def _wrap(tokens: list[str], max_line_chars: int) -> list[str]:
    """Greedy word wrap, which gives the fewest lines for the width."""
    lines: list[str] = []
    for token in tokens:
        if lines and len(lines[-1]) + 1 + len(token) <= max_line_chars:
            lines[-1] += " " + token
        else:
            lines.append(token)
    return lines


def _fits(tokens: list[str], max_line_chars: int, max_lines: int) -> bool:
    lines = _wrap(tokens, max_line_chars)
    return len(lines) <= max_lines and all(len(line) <= max_line_chars for line in lines)


def _split_lines(tokens: list[str], max_line_chars: int, max_lines: int) -> list[str]:
    """Lay a cue's words out in at most `max_lines` lines.

    Two lines break after the comma nearest the middle when that keeps both
    lines within `max_line_chars`, else at the boundary nearest the middle
    that does (or nearest the middle at all, when none does).
    """
    text = " ".join(tokens)
    if len(text) <= max_line_chars or max_lines <= 1 or len(tokens) == 1:
        return [text]
    if max_lines > 2:
        lines = _wrap(tokens, max_line_chars)
        return [*lines[: max_lines - 1], " ".join(lines[max_lines - 1 :])]
    breaks = []
    for index in range(1, len(tokens)):
        first, second = " ".join(tokens[:index]), " ".join(tokens[index:])
        fits = len(first) <= max_line_chars and len(second) <= max_line_chars
        breaks.append((abs(len(first) - len(second)), fits, tokens[index - 1].endswith(","), [first, second]))
    fitting = [entry for entry in breaks if entry[1]] or breaks
    commas = [entry for entry in fitting if entry[2]]
    return min(commas or fitting, key=lambda entry: entry[0])[3]


def _cue_words(segment: TimedSegment) -> list[tuple[float, float, str]]:
    """A segment's `(start, end, token)` words; with no word timings, one
    zero-length word per token, spread evenly over the segment."""
    if segment.words:
        return [(start, end, word.strip()) for start, end, word, _ in segment.words if word.strip()]
    tokens = segment.text.split()
    step = (segment.end - segment.start) / len(tokens) if tokens else 0.0
    return [(segment.start + index * step, segment.start + index * step, token) for index, token in enumerate(tokens)]


def build_cues(
    segments: Sequence[TimedSegment],
    max_line_chars: int,
    max_lines: int,
    max_duration: float,
    min_duration: float,
) -> list[Cue]:
    """Break timed segments into caption cues (durations in seconds).

    Each segment's words fill cues greedily. A cue closes after a word that
    ends a sentence, and before a word that wouldn't fit in `max_lines`
    lines of `max_line_chars` or would run the cue past `max_duration`; a
    single word too long for either gets a cue of its own. A cue never spans
    two segments, so it holds one speaker. A cue shorter than
    `min_duration` is extended to it, but never past the next cue's start.
    """
    cues: list[Cue] = []
    for segment in segments:
        current: list[tuple[float, float, str]] = []

        def close() -> None:
            if current:
                tokens = [token for _, _, token in current]
                lines = _split_lines(tokens, max_line_chars, max_lines)
                cues.append(Cue(current[0][0], current[-1][1], segment.speaker, lines))
                current.clear()

        for word in _cue_words(segment):
            if current and (
                not _fits([token for _, _, token in current] + [word[2]], max_line_chars, max_lines)
                or word[1] - current[0][0] > max_duration
            ):
                close()
            current.append(word)
            if _ends_sentence(word[2]):
                close()
        close()

    cues.sort(key=lambda cue: cue.start)
    for index, cue in enumerate(cues):
        if cue.end - cue.start < min_duration:
            end = cue.start + min_duration
            if index + 1 < len(cues):
                end = min(end, cues[index + 1].start)
            cues[index] = cue._replace(end=max(cue.end, end))
    return cues


def format_timestamp(seconds: float, separator: str) -> str:
    """`HH:MM:SS<separator>mmm`, rounded to whole ms; hours aren't capped at 99.
    SRT uses `,` and WebVTT `.`."""
    total_ms = round(seconds * 1000)
    hours, rest = divmod(total_ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, ms = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{ms:03d}"


def _seconds(value: float) -> float:
    return round(float(value), 3)


def write_timed_json(path: Path, segments: Sequence[TimedSegment], language: str | None) -> None:
    """Write openai-whisper's JSON transcript shape, with WhisperX's
    `speaker` on each segment and word. Times are float seconds from the
    start of the source recording; each `word` keeps its leading space, so
    a segment's words join back to its `text`."""
    data = {
        "text": " ".join(segment.text for segment in segments),
        "language": language,
        "segments": [
            {
                "id": index,
                "start": _seconds(segment.start),
                "end": _seconds(segment.end),
                "text": segment.text,
                "speaker": segment.speaker,
                "avg_logprob": float(segment.avg_logprob),
                "compression_ratio": float(segment.compression_ratio),
                "words": [
                    {
                        "word": word,
                        "start": _seconds(start),
                        "end": _seconds(end),
                        "probability": None if probability is None else float(probability),
                        "speaker": segment.speaker,
                    }
                    for start, end, word, probability in segment.words
                ],
            }
            for index, segment in enumerate(segments)
        ],
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_srt(path: Path, cues: Sequence[Cue]) -> None:
    """Write SubRip captions. SRT has no speaker field, so a cue starts with
    `Name: ` only when its speaker differs from the previous cue's."""
    blocks = []
    previous_speaker: str | None = None
    for index, cue in enumerate(cues, start=1):
        lines = list(cue.lines)
        if cue.speaker != previous_speaker:
            lines[0] = f"{cue.speaker}: {lines[0]}"
        previous_speaker = cue.speaker
        timing = f"{format_timestamp(cue.start, ',')} --> {format_timestamp(cue.end, ',')}"
        blocks.append("\n".join([str(index), timing, *lines]) + "\n")
    path.write_text("\n".join(blocks), encoding="utf-8")


def _vtt_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def write_vtt(path: Path, cues: Sequence[Cue]) -> None:
    """Write WebVTT captions, each cue tagged with its speaker's voice
    (`<v Name>`)."""
    blocks = ["WEBVTT\n"]
    for cue in cues:
        timing = f"{format_timestamp(cue.start, '.')} --> {format_timestamp(cue.end, '.')}"
        text = "\n".join(_vtt_escape(line) for line in cue.lines)
        blocks.append(f"{timing}\n<v {_vtt_escape(cue.speaker)}>{text}\n")
    path.write_text("\n".join(blocks), encoding="utf-8")
