"""Repetition collapse: word/phrase runs, run-on tokens and duplicate segments."""

import pytest

from snoozy_scribe.transcription.repetition import (
    REPETITION_MIN_REPEATS,
    SEGMENT_REPETITION_MIN_REPEATS,
    collapse_char_repetition,
    collapse_duplicate_segments,
    collapse_repetition,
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
