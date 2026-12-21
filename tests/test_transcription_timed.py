"""timed: word timings re-matched to cleaned text."""

import pytest

from snoozy_scribe.transcription.timed import TimedSegment, align_words, build_cues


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


RULES = dict(max_line_chars=42, max_lines=2, max_duration=7.0, min_duration=1.0)


def timed(text, start, end, speaker="Alice"):
    """A TimedSegment whose words are evenly spread over [start, end]."""
    tokens = text.split()
    step = (end - start) / len(tokens)
    word_list = [(start + i * step, start + (i + 1) * step, " " + token, 0.9) for i, token in enumerate(tokens)]
    return TimedSegment(start, end, speaker, text, -0.2, 1.0, word_list)


def test_each_sentence_gets_a_cue():
    cues = build_cues([timed("One here. Two there? Three now!", 0, 6)], **RULES)
    assert [cue.lines for cue in cues] == [["One here."], ["Two there?"], ["Three now!"]]


def test_long_sentence_fits_two_lines_of_42():
    text = (
        "The caravan rolled slowly through the valley while the scouts argued "
        "about which of the three passes would be safest tonight."
    )
    assert len(text) == 125
    cues = build_cues([timed(text, 0, 6)], **RULES)
    assert len(cues) == 2
    for cue in cues:
        assert len(cue.lines) <= 2
        assert all(len(line) <= 42 for line in cue.lines)
    assert " ".join(" ".join(cue.lines) for cue in cues) == text


def test_run_on_sentence_is_cut_at_max_duration():
    cues = build_cues([timed(" ".join(["go"] * 24), 0, 12)], **RULES)
    assert len(cues) >= 2
    assert all(cue.end - cue.start <= 7.0 for cue in cues)


def test_short_cue_extended_but_not_past_next():
    cues = build_cues([timed("Yes.", 0, 0.3), timed("No.", 5, 6, "Bob")], **RULES)
    assert (cues[0].start, cues[0].end) == (0, 1.0)
    cues = build_cues([timed("Yes.", 0, 0.3), timed("No.", 0.6, 1.6, "Bob")], **RULES)
    assert (cues[0].start, cues[0].end) == (0, 0.6)


def test_comma_break_preferred():
    text = "If we go left at the fork, we reach the old mill by dawn"
    [cue] = build_cues([timed(text, 0, 4)], **RULES)
    assert cue.lines == ["If we go left at the fork,", "we reach the old mill by dawn"]


def test_cue_never_mixes_speakers():
    cues = build_cues([timed("Hello there", 0, 1, "Alice"), timed("hi back", 1.1, 2, "Bob")], **RULES)
    assert [(cue.speaker, cue.lines) for cue in cues] == [("Alice", ["Hello there"]), ("Bob", ["hi back"])]


def test_segment_without_words_spreads_tokens():
    segment = TimedSegment(2.0, 4.0, "Alice", "Two words.", -0.2, 1.0, [])
    [cue] = build_cues([segment], **RULES)
    assert cue.lines == ["Two words."]
    assert cue.start == 2.0
