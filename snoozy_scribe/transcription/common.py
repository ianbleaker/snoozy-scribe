"""Types and helpers shared across the transcription pipeline modules."""

from __future__ import annotations

import re

from snoozy_scribe.config import DEFAULTS


class TranscriptionError(Exception):
    """A run can't continue. The message is shown as `error: <message>`."""


# Matches Whisper's own transcribe default: a segment above this gzip
# compression ratio is repetitive enough that Whisper already retried it
# at higher temperatures internally. If it's still above threshold here,
# every retry failed and Whisper fell back to the last (still bad)
# decode rather than dropping it.
COMPRESSION_RATIO_THRESHOLD = DEFAULTS["compression_ratio_threshold"]


# Matches Whisper's own transcribe default: a segment whose average
# per-token log-probability falls below this is a low-confidence decode —
# Whisper already retried it at higher temperatures internally, so a
# segment still below threshold here means every retry failed. Catches
# garbled/wrong-language hallucinations that compression_ratio_threshold
# misses, since made-up words are high-entropy (they don't compress well)
# even though the model had no real signal for them.
LOGPROB_THRESHOLD = DEFAULTS["logprob_threshold"]


class TranscriptionCancelled(Exception):
    """Raised once the user confirms cancellation via the Escape-then-y prompt."""


# (start, end, word, probability). `word` carries Whisper's leading space;
# `probability` is None for a word Whisper never timed (see timed.align_words).
Word = tuple[float, float, str, float | None]
# (start, end, text, compression_ratio, avg_logprob, words); `words` is empty
# when the run didn't ask Whisper for word timings.
Segment = tuple[float, float, str, float, float, tuple[Word, ...]]


_TRAILING_PUNCTUATION = re.compile(r"[.,!?;:\s]+$")


def normalize(text: str) -> str:
    """Lowercase and strip trailing punctuation/whitespace, for repeat/filler comparisons."""
    return _TRAILING_PUNCTUATION.sub("", text.lower())


_NON_PHRASE_CHARS = re.compile(r"[^a-z0-9'\- ]")


def normalize_phrase(text: str) -> str:
    """Normalize `text` for `backchannel_phrases` matching: lowercase, keep
    only letters/digits/apostrophes/hyphens/spaces, collapse whitespace, then
    collapse immediately repeated words ("Yeah, yeah, yeah." -> "yeah").
    """
    words = _NON_PHRASE_CHARS.sub("", " ".join(text.lower().split())).split()
    deduped = [word for index, word in enumerate(words) if index == 0 or word != words[index - 1]]
    return " ".join(deduped)
