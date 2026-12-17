"""Collapsing repetition hallucinations: repeated words, run-on tokens and duplicate segments."""

from __future__ import annotations

from snoozy_scribe.transcription.common import normalize


# Genuine emphasis ("no no no") repeats a handful of times at most; a
# repetition-hallucination loop runs for dozens or hundreds of words. Set well above
# normal speech's repeat count so collapse_repetition() only fires on loops.
REPETITION_MIN_REPEATS = 6
REPETITION_MAX_PHRASE_WORDS = 6

# A hallucination loop can also come out as one run-on token with no spaces
# (e.g. a single character repeated hundreds of times, tokenized as one
# "word"). Only worth checking on words far longer than any real one, so
# ordinary long words/interjections are never touched.
REPETITION_MIN_WORD_LENGTH_FOR_CHAR_COLLAPSE = 20
REPETITION_MAX_CHAR_PERIOD = 4

# A hallucination loop can also come out as several whole Whisper
# segments in a row with identical text, from one region's decode call
# (e.g. eight separate "! I have." segments) — collapse_repetition() can't
# see this since it only looks within one segment's own text. Unlike
# REPETITION_MIN_REPEATS (6, tuned above normal speech's within-segment
# repeat count), there's no legitimate reason for Whisper to emit two
# whole segments with verbatim-identical text back to back in one call, so
# this threshold is much lower.
SEGMENT_REPETITION_MIN_REPEATS = 2


def _collapse_runs(tokens: list[str], keys: list[str], min_repeats: int, max_period: int) -> list[str]:
    """Collapse a run of `min_repeats`+ immediately-repeated `keys` down to one.

    Generic over what a "token" is (a word or a single character) — the
    caller picks `tokens` (kept verbatim in the output) and `keys` (used for
    comparison, e.g. normalized/lowercased). At each position, tries period
    lengths from 1 up to `max_period`, smallest first, so a 1-token period
    ("H H H H") is preferred over a spuriously-matching longer one.
    """
    n = len(tokens)
    collapsed: list[str] = []
    i = 0
    while i < n:
        for period in range(1, max_period + 1):
            if i + period > n:
                continue
            phrase = keys[i : i + period]
            if any(key == "" for key in phrase):
                continue
            repeats = 1
            j = i + period
            while j + period <= n and keys[j : j + period] == phrase:
                repeats += 1
                j += period
            if repeats >= min_repeats:
                collapsed.extend(tokens[i : i + period])
                i = j
                break
        else:
            collapsed.append(tokens[i])
            i += 1
    return collapsed


def collapse_char_repetition(
    word: str,
    min_repeats: int = REPETITION_MIN_REPEATS,
    max_period: int = REPETITION_MAX_CHAR_PERIOD,
    min_word_length: int = REPETITION_MIN_WORD_LENGTH_FOR_CHAR_COLLAPSE,
) -> str:
    """Collapse a run-on repeated-character/substring hallucination in one word.

    Whisper occasionally hallucinates a single character (or short substring)
    repeated hundreds of times with no whitespace at all — e.g. "řřřřř...ř" —
    which `collapse_repetition()`'s word-splitting can't see since it's one
    token. Only applies to words at least `min_word_length` long, since no
    real word or interjection gets anywhere close to that; short ones (e.g.
    "hahaha") are left alone. Returns `word` unchanged if nothing collapses.
    """
    if len(word) < min_word_length:
        return word
    chars = list(word)
    collapsed = "".join(_collapse_runs(chars, [c.lower() for c in chars], min_repeats, max_period))
    return collapsed if len(collapsed) < len(word) else word


def collapse_duplicate_segments(
    segments: list[dict], min_repeats: int = SEGMENT_REPETITION_MIN_REPEATS
) -> list[dict]:
    """Collapse immediately-adjacent Whisper segments with identical text.

    Unlike `_collapse_runs()` (used elsewhere for words/chars), this keeps
    the *run's* end time, not just its first segment's — `merge_tracks()`
    merges on `next.start - prev.end`, so a collapsed segment reporting only
    its first duplicate's (earlier, shorter) end would understate the run's
    true duration and could wrongly suppress a legitimate merge with
    whatever comes after. Comparison key is `normalize()`d text. Called
    once per VAD region's Whisper `generate()` result, before that
    result's segments are used for anything else (the rolling
    `initial_prompt` or the caller's segment list) — see `transcribe_track()`.
    """
    collapsed: list[dict] = []
    i = 0
    n = len(segments)
    while i < n:
        key = normalize(segments[i]["text"])
        j = i + 1
        while j < n and normalize(segments[j]["text"]) == key:
            j += 1
        run = segments[i:j]
        if len(run) >= min_repeats:
            kept = dict(run[0])
            kept["end"] = run[-1]["end"]
            collapsed.append(kept)
        else:
            collapsed.extend(run)
        i = j
    return collapsed


def collapse_repetition(
    text: str,
    min_repeats: int = REPETITION_MIN_REPEATS,
    max_phrase_words: int = REPETITION_MAX_PHRASE_WORDS,
) -> str:
    """Collapse an immediately-repeated word/phrase run down to one occurrence.

    A repetition-hallucination loop repeats the same short (1-6 word) phrase
    dozens or hundreds of times in a row — e.g. "H H H H...", "listen listen
    listen...", "they all work there they all work there...". Collapses a
    run to its first occurrence once it repeats at least `min_repeats` times
    immediately in a row; see `_collapse_runs()`. Comparison is done on
    `normalize()`d words so trailing punctuation ("Sh," vs "Sh") and case
    don't block a match; the original word tokens (with punctuation/case)
    are kept in the output.

    Each resulting word is then also passed through
    `collapse_char_repetition()`, to catch a hallucination that came out as
    one long run-on token instead of repeated whitespace-separated words.

    Returns the text unchanged if no qualifying run is found.
    """
    words = text.split()
    normalized = [normalize(word) for word in words]
    collapsed_words = _collapse_runs(words, normalized, min_repeats, max_phrase_words)
    return " ".join(collapse_char_repetition(word) for word in collapsed_words)


def is_retry_exhausted(
    segment: dict,
    final_temperature: float,
    compression_ratio_threshold: float,
    logprob_threshold: float,
) -> bool:
    """True when Whisper gave up on `segment`: it was decoded at the ladder's
    last temperature and still fails a threshold, so Whisper kept that last
    sample for lack of a better one. A segment failing at a lower temperature
    isn't one: Whisper accepted it there for another reason."""
    return segment["temperature"] == final_temperature and (
        segment["compression_ratio"] > compression_ratio_threshold
        or segment["avg_logprob"] < logprob_threshold
    )


def collapse_retry_exhausted(
    segments: list[dict],
    final_temperature: float,
    compression_ratio_threshold: float,
    logprob_threshold: float,
) -> list[dict]:
    """Collapse each run of consecutive retry-exhausted segments into one (#218).

    Whisper scores a decode window, not a segment, so a run of failed segments
    is one window's last-resort sample: with mlx-audio, varied low-confidence
    text (often in another script) that `merge_tracks()` would otherwise flag
    line by line. The collapsed segment spans the run (first `start`, last
    `end`), joins its texts with single spaces, keeps the worst scores (max
    `compression_ratio`, min `avg_logprob`) so it still fails, and the first
    segment's `temperature`. Other segments, and a lone retry-exhausted one,
    pass through unchanged and in order.
    """
    def exhausted(segment: dict) -> bool:
        return is_retry_exhausted(segment, final_temperature, compression_ratio_threshold, logprob_threshold)

    collapsed: list[dict] = []
    i = 0
    n = len(segments)
    while i < n:
        if not exhausted(segments[i]):
            collapsed.append(segments[i])
            i += 1
            continue
        j = i + 1
        while j < n and exhausted(segments[j]):
            j += 1
        run = segments[i:j]
        if len(run) == 1:
            collapsed.append(run[0])
        else:
            kept = dict(run[0])
            kept["end"] = run[-1]["end"]
            kept["text"] = " ".join(segment["text"].strip() for segment in run)
            kept["compression_ratio"] = max(segment["compression_ratio"] for segment in run)
            kept["avg_logprob"] = min(segment["avg_logprob"] for segment in run)
            collapsed.append(kept)
        i = j
    return collapsed
