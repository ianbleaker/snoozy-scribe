"""timed: word timings re-matched to cleaned text."""

import pytest

from snoozy_scribe.transcription.timed import align_words


def words(*items):
    """`(start, end, text, probability)` words from `(text, start, end)` triples, prob 0.9."""
    return [(start, end, " " + text, 0.9) for text, start, end in items]


def joined(result):
    return "".join(word[2] for word in result).strip()


def check_join(text, result):
    assert joined(result) == " ".join(text.split())


def test_identical_text_passes_timings_through():
    raw = words(("Hello", 0.0, 0.4), ("there.", 0.5, 1.0))
    result = align_words("Hello there.", raw, 0.0)
    assert result == [(0.0, 0.4, " Hello", 0.9), (0.5, 1.0, " there.", 0.9)]
    check_join("Hello there.", result)


def test_vocabulary_replace_shares_the_span():
    raw = [(1.0, 1.2, " I", 0.9), (1.2, 2.0, " snooziscribe", 0.6), (2.0, 2.4, " works", 0.8)]
    text = "I Snoozy Scribe works"
    result = align_words(text, raw, 1.0)
    assert result[1] == (1.2, pytest.approx(1.6), " Snoozy", pytest.approx(0.6))
    assert result[2] == (pytest.approx(1.6), pytest.approx(2.0), " Scribe", pytest.approx(0.6))
    assert result[3] == (2.0, 2.4, " works", 0.8)
    check_join(text, result)


def test_repetition_collapse_deletes_repeats():
    raw = words(("no", 0, 1), ("no", 1, 2), ("no", 2, 3), ("no", 3, 4), ("stop", 4, 5))
    result = align_words("no stop", raw, 0.0)
    assert [word[2] for word in result] == [" no", " stop"]
    assert result[1][:2] == (4, 5)
    check_join("no stop", result)


def test_stripped_hallucination_at_end_is_dropped():
    raw = words(("See", 0, 0.3), ("you.", 0.3, 0.6), ("Thanks", 1, 1.3), ("for", 1.3, 1.4), ("watching!", 1.4, 2))
    result = align_words("See you.", raw, 0.0)
    assert result == words(("See", 0, 0.3), ("you.", 0.3, 0.6))
    check_join("See you.", result)


def test_insert_with_no_previous_word_lands_at_segment_start():
    raw = words(("there", 3.5, 4.0))
    result = align_words("Well there", raw, 3.0)
    assert result[0] == (3.0, 3.0, " Well", None)
    assert result[1] == (3.5, 4.0, " there", 0.9)
    check_join("Well there", result)


def test_empty_words_give_zero_length_tokens():
    result = align_words("  Two   words ", [], 7.5)
    assert result == [(7.5, 7.5, " Two", None), (7.5, 7.5, " words", None)]
    check_join("  Two   words ", result)


def test_punctuation_only_difference_counts_as_equal():
    raw = words(("okay", 2.0, 2.5))
    result = align_words("Okay.", raw, 2.0)
    assert result == [(2.0, 2.5, " Okay.", 0.9)]
    check_join("Okay.", result)
