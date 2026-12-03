"""Co-located mic bleed: dropping a line one track picked up from another."""

from __future__ import annotations

import difflib

import numpy as np

from snoozy_scribe.transcript_format import bleed_marker
from snoozy_scribe.transcription.common import normalize


# 10ms envelope frames per second, see ENVELOPE_FRAME_SAMPLES.
_ENVELOPE_FRAMES_PER_SECOND = 100
# A pair's span is widened to at least this long so the level/correlation
# checks have enough frames to mean anything on a one-word segment.
BLEED_MIN_SPAN_S = 1.0
# The quieter track counts as "active" (carrying sound, not silence) over a
# span if at least this fraction of its frames are above BLEED_ACTIVE_DB.
BLEED_ACTIVE_DB = -60.0
BLEED_ACTIVE_FRACTION = 0.2
# Envelope correlation is the max over lags of +/- this many frames
# (150ms), covering the 50-110ms network offset measured between tracks.
BLEED_MAX_LAG_FRAMES = 15
# The shorter text needs this many words before word containment counts
# towards text similarity, so "Okay." never "contains" a longer line.
BLEED_MIN_CONTAINMENT_WORDS = 3


def _bleed_text_similarity(text_a: str, text_b: str) -> float:
    """Max of SequenceMatcher ratio and word containment of the normalized texts.

    Returns 0 when either text normalizes to empty."""
    normalized_a, normalized_b = normalize(text_a), normalize(text_b)
    if not normalized_a or not normalized_b:
        return 0.0
    score = difflib.SequenceMatcher(None, normalized_a, normalized_b).ratio()
    words_a = {normalize(word) for word in text_a.split()} - {""}
    words_b = {normalize(word) for word in text_b.split()} - {""}
    shorter = min(len(words_a), len(words_b))
    if shorter >= BLEED_MIN_CONTAINMENT_WORDS:
        score = max(score, len(words_a & words_b) / shorter)
    return score


def _envelope_db(rms: np.ndarray) -> np.ndarray:
    return 20 * np.log10(rms.astype(np.float64) + 1e-10)


def _max_lagged_correlation(x: np.ndarray, y: np.ndarray, max_lag: int) -> float:
    """Max Pearson correlation of `x` and `y` over lags -max_lag..+max_lag.

    A lag whose overlap is under half the span, or where either slice has
    zero variance, contributes 0."""
    n = len(x)
    best = 0.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = x[lag:], y[: n - lag]
        else:
            a, b = x[: n + lag], y[-lag:]
        if len(a) < max(2, n // 2):
            continue
        if a.std() == 0 or b.std() == 0:
            continue
        best = max(best, float(np.corrcoef(a, b)[0, 1]))
    return best


def dedup_bleed(
    transcripts: dict[str, list[tuple[float, float, str, float, float]]],
    envelopes: dict[str, np.ndarray],
    window_start: float,
    speaker_names: dict[str, str],
    level_gap_db: float,
    min_correlation: float,
    text_similarity: float,
    max_offset_s: float,
    show_markers: bool,
    verbose: bool,
) -> tuple[dict[str, list[tuple[float, float, str, float, float]]], dict[str, int]]:
    """Drop cross-track duplicate segments caused by co-located mic bleed.

    A pair of segments on different tracks, starting within `max_offset_s`
    with matching text, is bleed only if the audio agrees: the quieter
    track is active over the span (not silent — a silent quieter track
    means someone repeated the line), its loudness envelope correlates with
    the louder track's, and the level gap is large enough. Bleed drops the
    quieter segment; a matching pair with an active quieter track that
    misses the gap/correlation thresholds is kept and counted as ambiguous,
    optionally marked.

    `envelopes` are `compute_envelope()` output per track, with index 0 at
    `window_start`. Runs before `merge_tracks()`, while segments still carry
    their own start/end times.
    """
    stats = {"bleed_deduped": 0, "bleed_ambiguous": 0}
    flat = sorted(
        (segment[0], username, index)
        for username, segments in transcripts.items()
        for index, segment in enumerate(segments)
    )
    dropped: set[tuple[str, int]] = set()
    markers: dict[tuple[str, int], str] = {}

    def frame(seconds: float) -> int:
        return int((seconds - window_start) * _ENVELOPE_FRAMES_PER_SECOND)

    for i, (start_a, user_a, index_a) in enumerate(flat):
        for start_b, user_b, index_b in flat[i + 1 :]:
            if start_b - start_a > max_offset_s:
                break
            if (user_a, index_a) in dropped:
                break
            if user_b == user_a or (user_b, index_b) in dropped:
                continue
            segment_a = transcripts[user_a][index_a]
            segment_b = transcripts[user_b][index_b]
            if _bleed_text_similarity(segment_a[2], segment_b[2]) < text_similarity:
                continue

            span_start = min(segment_a[0], segment_b[0])
            span_end = max(segment_a[1], segment_b[1], span_start + BLEED_MIN_SPAN_S)
            first, last = max(0, frame(span_start)), frame(span_end)
            if user_a not in envelopes or user_b not in envelopes:
                continue
            rms_a = envelopes[user_a][first:last]
            rms_b = envelopes[user_b][first:last]
            length = min(len(rms_a), len(rms_b))
            if length == 0:
                continue
            rms_a, rms_b = rms_a[:length], rms_b[:length]

            level_a = 20 * np.log10(np.sqrt(np.mean(rms_a.astype(np.float64) ** 2)) + 1e-10)
            level_b = 20 * np.log10(np.sqrt(np.mean(rms_b.astype(np.float64) ** 2)) + 1e-10)
            if level_a >= level_b:
                louder, quieter, quieter_index, quieter_rms = user_a, user_b, index_b, rms_b
            else:
                louder, quieter, quieter_index, quieter_rms = user_b, user_a, index_a, rms_a
            gap = abs(level_a - level_b)

            if np.mean(_envelope_db(quieter_rms) > BLEED_ACTIVE_DB) < BLEED_ACTIVE_FRACTION:
                continue

            correlation = _max_lagged_correlation(
                _envelope_db(rms_a), _envelope_db(rms_b), BLEED_MAX_LAG_FRAMES
            )
            if gap >= level_gap_db and correlation >= min_correlation:
                dropped.add((quieter, quieter_index))
                markers.pop((quieter, quieter_index), None)
                stats["bleed_deduped"] += 1
                decision = f"dropped {quieter}"
            else:
                markers.setdefault((quieter, quieter_index), speaker_names.get(louder, louder))
                stats["bleed_ambiguous"] += 1
                decision = "ambiguous"
            if verbose:
                hours, rest = divmod(int(span_start), 3600)
                print(
                    f"  bleed? {hours:02d}:{rest // 60:02d}:{rest % 60:02d} "
                    f"{user_a}/{user_b} gap={gap:.1f}dB corr={correlation:.2f} -> {decision}"
                )

    deduped: dict[str, list[tuple[float, float, str, float, float]]] = {}
    for username, segments in transcripts.items():
        kept = []
        for index, segment in enumerate(segments):
            if (username, index) in dropped:
                continue
            louder_name = markers.get((username, index))
            if show_markers and louder_name is not None:
                start, end, text, compression_ratio, avg_logprob = segment
                segment = (
                    start, end, bleed_marker(louder_name) + text, compression_ratio, avg_logprob
                )
            kept.append(segment)
        deduped[username] = kept
    return deduped, stats
