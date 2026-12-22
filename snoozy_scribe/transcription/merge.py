"""Merging per-track segments into one transcript: flagging, pruning and laughter runs."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timedelta

from snoozy_scribe.text_filters import strip_hallucination_phrases
from snoozy_scribe.transcript_format import BLEED_PREFIX_RE, INAUDIBLE_PLACEHOLDER, LAUGHTER_MARKER
from snoozy_scribe.transcription.common import (
    COMPRESSION_RATIO_THRESHOLD,
    LOGPROB_THRESHOLD,
    Segment,
    normalize,
    normalize_phrase,
)
from snoozy_scribe.transcription.repetition import collapse_repetition
from snoozy_scribe.transcription.timed import TimedSegment, align_words


# A Unicode replacement character means Whisper's decode produced a byte
# sequence that isn't even valid text in the language it guessed — never a
# legitimate transcription.
_REPLACEMENT_CHAR = "�"

# Script families distinct enough that seeing two-plus of them in one short
# segment (alongside Latin, which speaker names/loanwords/URLs can
# legitimately mix in) is a strong wrong-language hallucination signal, not
# real code-switching — real code-switching stays within one language's
# script(s) for a whole utterance, not several unrelated ones in one line.
# CJK/HIRAGANA/KATAKANA are one family, not three: a single real Japanese
# sentence routinely mixes kanji and kana.
_SCRIPT_FAMILIES = {
    "CYRILLIC": "CYRILLIC",
    "CJK": "CJK",
    "HIRAGANA": "CJK",
    "KATAKANA": "CJK",
    "HANGUL": "HANGUL",
    "ARABIC": "ARABIC",
    "HEBREW": "HEBREW",
    "GREEK": "GREEK",
    "THAI": "THAI",
    "DEVANAGARI": "DEVANAGARI",
}


def _script_of(char: str) -> str | None:
    """Return a coarse non-Latin script family name for `char`, or None if it's
    Latin, a digit, punctuation, or whitespace (all of which are ignored)."""
    try:
        name = unicodedata.name(char)
    except ValueError:
        return None
    for marker, family in _SCRIPT_FAMILIES.items():
        if marker in name:
            return family
    return None


def looks_garbled(text: str) -> bool:
    """Return True if `text` contains a Unicode replacement character, a mix
    of two or more unrelated non-Latin scripts (e.g. Cyrillic and CJK in the
    same line), or a single word mixing Latin letters with a non-Latin
    script ("abra제") — all signal a wrong-language/garbled decode that
    compression_ratio and avg_logprob can miss, since a short, varied
    hallucinated line doesn't always compress poorly or read as
    low-confidence to Whisper itself. A real name or loanword in another
    script stands as its own word, so one non-Latin script alongside Latin
    words is still allowed.
    """
    if _REPLACEMENT_CHAR in text:
        return True
    scripts = {script for script in (_script_of(char) for char in text) if script is not None}
    if len(scripts) > 1:
        return True
    return bool(scripts) and any(
        any(_script_of(char) for char in word) and any(char.isascii() and char.isalpha() for char in word)
        for word in text.split()
    )


# Speaker/text of the single line a multi-speaker laughter run collapses to;
# keeps the `[ts] Speaker: text` grammar downstream parsers rely on.
LAUGHTER_SPEAKER = "Table"

_LAUGH_ANNOTATION = re.compile(
    r"^[(\[*]?\s*(?:laugh(?:s|ing|ter)?|chuckles?|giggles?)\s*[)\]*]?[.!]*$", re.IGNORECASE
)
_LAUGH_WORD = re.compile(r"^(?:a?h+[ae]+)+h*$")
_LAUGH_ABBREVIATIONS = {"lol", "lmao", "lmfao"}
_NON_LETTERS = re.compile(r"[^a-z]")


def is_laughter(text: str) -> bool:
    """Return True if `text` is laughter and nothing else: a laugh annotation
    ("(laughs)", "[Laughter]", "*chuckles*") or a line whose every word is a
    laugh ("Ha ha ha.", "hehehehe", "lol"). Matched by pattern rather than
    via `filler_words`, so `merge_tracks()` can find multi-speaker laughter
    runs before anything drops them.
    """
    stripped = text.strip()
    if _LAUGH_ANNOTATION.match(stripped):
        return True
    words = [_NON_LETTERS.sub("", word) for word in stripped.lower().split()]
    words = [word for word in words if word]
    if not words:
        return False
    return all(_LAUGH_WORD.match(word) or word in _LAUGH_ABBREVIATIONS for word in words)


def merge_tracks(
    timestamp_base: datetime,
    transcripts: dict[str, list[Segment]],
    merge_gap_seconds: float,
    filler_words: list[str],
    compression_ratio_threshold: float = COMPRESSION_RATIO_THRESHOLD,
    logprob_threshold: float = LOGPROB_THRESHOLD,
    include_inaudible_placeholders: bool = False,
    hallucination_patterns: list[re.Pattern] | None = None,
    shared_spans: dict[str, list[tuple[float, float, str]]] | None = None,
    backchannel_phrases: list[str] | None = None,
    collapse_laughter: bool = True,
    laughter_run_gap_seconds: float = 5.0,
) -> tuple[
    list[tuple[datetime, str, str]],
    list[tuple[datetime, str, str]],
    dict[str, int],
    set[str],
    list[tuple[datetime, str, str]],
    list[TimedSegment],
]:
    """Interleave per-track segments into one chronological transcript.

    Consecutive segments from the same speaker (per-track, ignoring what
    other speakers' tracks were doing at the same time) are merged into one
    line when the silence between them (`next.start - prev.end`) is at most
    `merge_gap_seconds`.

    A segment is dropped entirely if its text, normalized (lowercased,
    trailing punctuation stripped), is empty — this catches not just a
    literal empty string but punctuation-only noise like "." or "..." that
    Whisper emits for near-silence — or exactly matches an entry in
    `filler_words` (whole-line match only), or matches the previous surviving
    segment from the same speaker with the same flagged/unflagged status
    (repeat dedup, also normalized so "Okay."/"okay"/"Okay," collapse). The
    original, non-normalized text is kept for whichever occurrence is
    emitted.

    Segments whose compression ratio is still above
    `compression_ratio_threshold`, or whose average log-probability is still
    below `logprob_threshold`, after Whisper's own temperature fallback
    are flagged with a "!! " prefix rather than silently emitted — either
    means Whisper itself treated the decode as a failure (repetition or
    low-confidence, respectively) and had nothing better to fall back to.
    These must be the same thresholds passed to `transcribe_track`'s
    `compression_ratio_threshold`/`logprob_threshold`, since a segment's
    ratio and log-probability are only meaningful relative to the thresholds
    that drove its own retries. A segment is also flagged, regardless of
    either threshold, when `looks_garbled()` finds a Unicode replacement
    character, a mix of unrelated non-Latin scripts, or a word mixing Latin
    with a non-Latin script — all catch
    wrong-language decodes that stay short/varied enough to read as
    high-confidence to Whisper itself. A decode window Whisper gave up on
    (retries exhausted) arrives as one segment, so it is flagged once (see
    `transcribe_track()`).

    Before anything else, every `hallucination_patterns` match (Whisper's
    stock silence phrases, e.g. "Thanks for watching!") is removed from the
    segment's text as a substring, so a phrase never gets glued onto real
    speech by the same-speaker merge. A segment left with nothing word-like
    is dropped; either way it counts toward `hallucination_stripped`, and
    the removed text is not reported in `flagged_lines` — it's known junk.

    Every segment's text is then passed through `collapse_repetition()`
    ahead of flagging and merging, regardless of its compression ratio — a
    repetition-hallucination loop can be diluted below the ratio threshold
    if it's only part of a longer segment. The collapsed text is what gets
    flagged/merged downstream, but a collapse alone doesn't flag the
    segment: genuine speech (emphatic "no, no, no...", onomatopoeia,
    laughter) repeats past the run threshold with clean ratio/logprob, while
    a real loop also trips one of the two checks above.

    A flagged segment (either way) is exempt from filler-word dropping, and
    is never merged with a neighbor in either direction — it's always
    emitted as its own line for human review. It's still subject to repeat
    dedup against an immediately preceding *also-flagged* segment with the
    same text, though: `transcribe_track()`'s `collapse_duplicate_segments()`
    already collapses this within a single region's decode call, but a
    hallucination loop split across region or track-merge boundaries could
    still produce several adjacent identical flagged segments here, and
    there's no legitimate reason to review the same flagged line twice. An
    unflagged segment never dedups against a flagged one (or vice versa)
    even with identical text, so a distinct flagged line is never silently
    absorbed into unrelated surrounding speech.

    A flagged line's original garbled text is always returned in
    `flagged_lines` (same shape as `merged`) for the caller to write to a
    companion errors file. Whether it also gets a `!! [inaudible]`
    placeholder line in `merged` is controlled by
    `include_inaudible_placeholders`: by default (False) a flagged line is
    dropped from `merged` entirely, so the final transcript reads as
    continuous speech with review-worthy gaps only visible in the errors
    file; set True to keep an inline marker at each flagged line's position.
    Either way, flagged text never merges into a neighboring buffered line,
    and repeat dedup against an adjacent flagged segment (above) always
    compares the original text, not the placeholder.

    `shared_spans` maps a username to `(start, end, label)` spans where that
    track carries several players (`--shared-mic`). A segment whose start
    falls in `[start, end)` is emitted under `label` instead of the
    username, flagged or not, and always as its own line: it never merges
    with a neighbor in either direction, so each line can still be
    attributed to one player by hand. Every label used is returned in
    `shared_labels`, so the caller can skip `speaker_map` for it.

    An unflagged segment whose `normalize_phrase()` text is in
    `backchannel_phrases` ("yeah", "uh-huh", ...) is dropped as crosstalk
    when its midpoint falls inside a segment on another track that is itself
    real speech (not a backchannel or laughter), unless it ends in "?". A
    backchannel nobody else is talking over is kept. An empty or None list
    disables this rule.

    With `collapse_laughter`, every unflagged `is_laughter()` segment is
    pulled out of the per-track flow. Laughs from 2+ distinct tracks, each
    starting within `laughter_run_gap_seconds` of the latest end so far, are
    collapsed into one `LAUGHTER_SPEAKER: LAUGHTER_MARKER` line at the run's
    first start (`LAUGHTER_SPEAKER` is returned in `shared_labels`); any other
    laugh is dropped.

    Every line removed by filler, crosstalk or laughter is returned in
    `pruned_lines` (same shape as `merged`, text prefixed with `(filler)`,
    `(crosstalk)`, `(laughter)` or `(laughter-run)`) for the caller to write
    to a companion audit file.

    Also returns a stats dict counting what was pruned along the way
    (`segments_total`, `empty_dropped`, `hallucination_stripped`,
    `repetition_collapsed`, `filler_dropped`, `crosstalk_dropped`,
    `laughter_dropped`, `laughter_runs_collapsed`, `repeat_deduped`,
    `flagged_for_review`), for the caller to report and to record in the
    transcript's frontmatter.

    Finally returns `timed_segments`, sorted by start: one `TimedSegment` per
    Whisper segment that reached `merged` as real speech (never a flagged,
    laughter or pruned one), under its merged speaker or shared-mic label,
    with its cleaned text minus any bleed marker and its words re-matched
    to that text (`align_words`). Unlike `merged`, same-speaker segments
    stay separate, and times are seconds, not `timestamp_base` datetimes.
    """
    merged: list[tuple[datetime, str, str]] = []
    flagged_lines: list[tuple[datetime, str, str]] = []
    pruned_lines: list[tuple[datetime, str, str]] = []
    shared_labels: set[str] = set()
    timed_segments: list[TimedSegment] = []
    normalized_filler_words = {normalize(word) for word in filler_words}
    normalized_backchannels = {normalize_phrase(phrase) for phrase in backchannel_phrases or []}
    normalized_backchannels.discard("")
    stats = {
        "segments_total": 0,
        "empty_dropped": 0,
        "hallucination_stripped": 0,
        "repetition_collapsed": 0,
        "filler_dropped": 0,
        "crosstalk_dropped": 0,
        "laughter_dropped": 0,
        "laughter_runs_collapsed": 0,
        "repeat_deduped": 0,
        "flagged_for_review": 0,
    }

    # Per-track spans of real speech that a backchannel on another track can
    # be "said over". Taken before the same-speaker merge, which loses end times.
    host_intervals: dict[str, list[tuple[float, float]]] = {}
    if normalized_backchannels:
        for username, segments in transcripts.items():
            host_intervals[username] = [
                (start, end)
                for start, end, text, *_ in segments
                if normalize_phrase(text) not in normalized_backchannels
                and normalize_phrase(text) != ""
                and not is_laughter(text)
            ]
    laugh_segments: list[tuple[float, float, str, str]] = []

    for username, segments in transcripts.items():
        spans = (shared_spans or {}).get(username, [])
        previous_normalized: str | None = None
        previous_flagged = False
        buffer_start: float | None = None
        buffer_end: float | None = None
        buffer_text: str | None = None

        for start, end, text, compression_ratio, avg_logprob, words in segments:
            stats["segments_total"] += 1
            stripped = text.strip()
            if hallucination_patterns:
                cleaned, hits = strip_hallucination_phrases(stripped, hallucination_patterns)
                if hits:
                    stats["hallucination_stripped"] += 1
                    if normalize(cleaned) == "":
                        continue
                    stripped = cleaned
            if normalize(stripped) == "":
                stats["empty_dropped"] += 1
                continue
            collapsed_text = collapse_repetition(stripped)
            # collapse_repetition() re-joins words with single spaces, so compare
            # against the same whitespace-normalized text; otherwise a stray
            # double space would count as a repetition collapse and get flagged.
            repetition_collapsed = collapsed_text != " ".join(stripped.split())
            if repetition_collapsed:
                stats["repetition_collapsed"] += 1
            stripped = collapsed_text
            # A collapse alone doesn't flag: a real loop also trips the ratio or
            # logprob check, and genuine speech ("no, no, no...", onomatopoeia,
            # laughter) can repeat past REPETITION_MIN_REPEATS with clean scores.
            flagged = (
                compression_ratio > compression_ratio_threshold
                or avg_logprob < logprob_threshold
                or looks_garbled(stripped)
            )
            if collapse_laughter and not flagged and is_laughter(stripped):
                laugh_segments.append((start, end, username, stripped))
                continue
            if (
                not flagged
                and not stripped.endswith("?")
                and normalize_phrase(stripped) in normalized_backchannels
            ):
                midpoint = (start + end) / 2
                if any(
                    host_start <= midpoint <= host_end
                    for other, intervals in host_intervals.items()
                    if other != username
                    for host_start, host_end in intervals
                ):
                    stats["crosstalk_dropped"] += 1
                    timestamp = timestamp_base + timedelta(seconds=start)
                    pruned_lines.append((timestamp, username, f"(crosstalk) {stripped}"))
                    continue
            normalized = normalize(stripped)
            if not flagged and normalized in normalized_filler_words:
                stats["filler_dropped"] += 1
                timestamp = timestamp_base + timedelta(seconds=start)
                pruned_lines.append((timestamp, username, f"(filler) {stripped}"))
                continue
            if normalized == previous_normalized and flagged == previous_flagged:
                stats["repeat_deduped"] += 1
                continue
            previous_normalized = normalized
            previous_flagged = flagged
            shared_label = next(
                (label for span_start, span_end, label in spans if span_start <= start < span_end),
                None,
            )
            speaker = shared_label or username
            if shared_label is not None:
                shared_labels.add(shared_label)

            def add_timed() -> None:
                timed_text = BLEED_PREFIX_RE.sub("", stripped)
                timed_segments.append(
                    TimedSegment(
                        start, end, speaker, timed_text, avg_logprob, compression_ratio,
                        align_words(timed_text, words, start),
                    )
                )

            if flagged or shared_label is not None:
                if buffer_text is not None:
                    timestamp = timestamp_base + timedelta(seconds=buffer_start)
                    merged.append((timestamp, username, buffer_text))
                    buffer_start = buffer_end = buffer_text = None
                timestamp = timestamp_base + timedelta(seconds=start)
                if not flagged:
                    merged.append((timestamp, speaker, stripped))
                    add_timed()
                    continue
                stats["flagged_for_review"] += 1
                flagged_lines.append((timestamp, speaker, stripped))
                if include_inaudible_placeholders:
                    merged.append((timestamp, speaker, INAUDIBLE_PLACEHOLDER))
                continue

            if buffer_text is not None and start - buffer_end <= merge_gap_seconds:
                buffer_text = f"{buffer_text} {stripped}"
                buffer_end = end
            else:
                if buffer_text is not None:
                    timestamp = timestamp_base + timedelta(seconds=buffer_start)
                    merged.append((timestamp, username, buffer_text))
                buffer_start, buffer_end, buffer_text = start, end, stripped
            add_timed()

        if buffer_text is not None:
            timestamp = timestamp_base + timedelta(seconds=buffer_start)
            merged.append((timestamp, username, buffer_text))

    laugh_segments.sort(key=lambda entry: entry[0])
    clusters: list[list[tuple[float, float, str, str]]] = []
    cluster_end = 0.0
    for laugh in laugh_segments:
        if clusters and laugh[0] <= cluster_end + laughter_run_gap_seconds:
            clusters[-1].append(laugh)
            cluster_end = max(cluster_end, laugh[1])
        else:
            clusters.append([laugh])
            cluster_end = laugh[1]
    for cluster in clusters:
        is_run = len({username for _, _, username, _ in cluster}) >= 2
        if is_run:
            merged.append(
                (timestamp_base + timedelta(seconds=cluster[0][0]), LAUGHTER_SPEAKER, LAUGHTER_MARKER)
            )
            shared_labels.add(LAUGHTER_SPEAKER)
            stats["laughter_runs_collapsed"] += 1
        reason = "laughter-run" if is_run else "laughter"
        for start, _, username, text in cluster:
            stats["laughter_dropped"] += 1
            pruned_lines.append((timestamp_base + timedelta(seconds=start), username, f"({reason}) {text}"))

    merged.sort(key=lambda entry: entry[0])
    flagged_lines.sort(key=lambda entry: entry[0])
    pruned_lines.sort(key=lambda entry: entry[0])
    timed_segments.sort(key=lambda segment: segment.start)
    return merged, flagged_lines, stats, shared_labels, pruned_lines, timed_segments
