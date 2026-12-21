"""Timed outputs: word timings re-matched to cleaned text.

Stdlib only, so it can be unit-tested without mlx.
"""

from __future__ import annotations

import difflib
import string
from collections.abc import Sequence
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
