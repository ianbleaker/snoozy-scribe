"""Repetition collapse: word/phrase runs, run-on tokens and duplicate segments."""

import pytest

from snoozy_scribe.transcription.repetition import (
    REPETITION_MIN_REPEATS,
    SEGMENT_REPETITION_MIN_REPEATS,
    collapse_char_repetition,
    collapse_duplicate_segments,
    collapse_repetition,
    collapse_retry_exhausted,
    is_retry_exhausted,
)


@pytest.mark.parametrize(
    "repeats,expected",
    [
        (REPETITION_MIN_REPEATS - 1, " ".join(["listen"] * (REPETITION_MIN_REPEATS - 1))),
        (REPETITION_MIN_REPEATS, "listen"),
        (REPETITION_MIN_REPEATS + 1, "listen"),
    ],
)
def test_collapse_repetition_word_threshold(repeats, expected):
    assert collapse_repetition(" ".join(["listen"] * repeats)) == expected


def test_collapse_repetition_phrase_keeps_first_tokens_verbatim():
    text = " ".join(["They all work there,"] * REPETITION_MIN_REPEATS) + " done."
    assert collapse_repetition(text) == "They all work there, done."


def test_collapse_repetition_ignores_case_and_trailing_punctuation():
    assert collapse_repetition("Sh, sh SH sh. sh sh") == "Sh,"


def test_collapse_repetition_leaves_normal_speech():
    assert collapse_repetition("no no no, not that one") == "no no no, not that one"


@pytest.mark.parametrize(
    "word,expected",
    [
        ("ř" * 30, "ř"),
        ("hahahaha", "hahahaha"),  # under the minimum word length
        ("abcd" * (REPETITION_MIN_REPEATS - 1), "abcd" * (REPETITION_MIN_REPEATS - 1)),
        ("abcd" * REPETITION_MIN_REPEATS, "abcd"),
        ("abcd" * (REPETITION_MIN_REPEATS + 1), "abcd"),
    ],
)
def test_collapse_char_repetition(word, expected):
    assert collapse_char_repetition(word) == expected


def test_collapse_repetition_runs_char_collapse_per_word():
    assert collapse_repetition("well " + "ř" * 30) == "well ř"


def _seg(start, end, text):
    return {"start": start, "end": end, "text": text}


def test_collapse_duplicate_segments_under_threshold_unchanged():
    segments = [_seg(0, 1, "Hello."), _seg(1, 2, "There.")]
    assert collapse_duplicate_segments(segments) == segments


def test_collapse_duplicate_segments_at_threshold_keeps_run_end():
    segments = [_seg(i, i + 1, " I have.") for i in range(SEGMENT_REPETITION_MIN_REPEATS)]
    assert collapse_duplicate_segments(segments) == [
        _seg(0, SEGMENT_REPETITION_MIN_REPEATS, " I have.")
    ]


def test_collapse_duplicate_segments_over_threshold_normalized():
    segments = [_seg(0, 1, "I have."), _seg(1, 2, "i have"), _seg(2, 3, "I HAVE!"), _seg(3, 4, "Next.")]
    assert collapse_duplicate_segments(segments) == [_seg(0, 3, "I have."), _seg(3, 4, "Next.")]


def test_collapse_duplicate_segments_custom_threshold():
    segments = [_seg(0, 1, "Again."), _seg(1, 2, "Again.")]
    assert collapse_duplicate_segments(segments, min_repeats=3) == segments


FINAL_T = 0.8
CR, LP = 2.2, -1.0


def _w(start, end, text, temperature=0.0, cr=1.5, lp=-0.3):
    return {"start": start, "end": end, "text": text, "temperature": temperature,
            "compression_ratio": cr, "avg_logprob": lp}


def _collapse(segments):
    return collapse_retry_exhausted(segments, FINAL_T, CR, LP)


def test_is_retry_exhausted():
    assert is_retry_exhausted(_w(0, 1, "x", FINAL_T, lp=-4.0), FINAL_T, CR, LP)
    assert is_retry_exhausted(_w(0, 1, "x", FINAL_T, cr=3.0), FINAL_T, CR, LP)
    assert not is_retry_exhausted(_w(0, 1, "x", FINAL_T), FINAL_T, CR, LP)
    assert not is_retry_exhausted(_w(0, 1, "x", 0.6, lp=-4.0), FINAL_T, CR, LP)


def test_collapse_retry_exhausted_no_failures_unchanged():
    segments = [_w(0, 1, " Hello."), _w(1, 2, " There.", 0.2)]
    assert _collapse(segments) == segments


def test_collapse_retry_exhausted_run_in_middle():
    segments = [
        _w(0, 1, " Before."),
        _w(1, 2, " giung", FINAL_T, cr=1.4, lp=-4.0),
        _w(2, 3, " наagh這", FINAL_T, cr=1.9, lp=-5.5),
        _w(3, 4, " contrary", FINAL_T, cr=1.2, lp=-4.5),
        _w(4, 5, " After."),
    ]
    assert _collapse(segments) == [
        segments[0],
        _w(1, 4, "giung наagh這 contrary", FINAL_T, cr=1.9, lp=-5.5),
        segments[4],
    ]


def test_collapse_retry_exhausted_two_separate_runs():
    segments = [
        _w(0, 1, " a", FINAL_T, lp=-4.0),
        _w(1, 2, " b", FINAL_T, lp=-4.0),
        _w(2, 3, " Clean."),
        _w(3, 4, " c", FINAL_T, lp=-4.0),
        _w(4, 5, " d", FINAL_T, lp=-4.0),
    ]
    result = _collapse(segments)
    assert [s["text"] for s in result] == ["a b", " Clean.", "c d"]
    assert [(s["start"], s["end"]) for s in result] == [(0, 2), (2, 3), (3, 5)]


def test_collapse_retry_exhausted_passing_final_temperature_unchanged():
    segments = [_w(0, 1, " Ha ha ha.", FINAL_T, lp=-0.5), _w(1, 2, " Real sentence.", FINAL_T, lp=-0.6)]
    assert _collapse(segments) == segments


def test_collapse_retry_exhausted_lower_temperature_failure_unchanged():
    segments = [_w(0, 1, " a", 0.6, lp=-4.0), _w(1, 2, " b", 0.6, lp=-4.0)]
    assert _collapse(segments) == segments


def test_collapse_retry_exhausted_single_failure_unchanged():
    segments = [_w(0, 1, " Clean."), _w(1, 2, " x", FINAL_T, lp=-4.0)]
    assert _collapse(segments) == segments
