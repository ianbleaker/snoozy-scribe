"""timed: word timings re-matched to cleaned text, caption cues and writers."""

import json

import pytest

from snoozy_scribe.transcription.timed import (
    Cue,
    TimedSegment,
    align_words,
    build_cues,
    format_timestamp,
    write_srt,
    write_timed_json,
    write_vtt,
)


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


def test_format_timestamp():
    assert format_timestamp(3725.5, ",") == "01:02:05,500"
    assert format_timestamp(0.0004, ".") == "00:00:00.000"
    assert format_timestamp(360000.0, ".") == "100:00:00.000"


def test_timed_json_shape(tmp_path):
    words = [(1.23456, 1.5, " Hello", 0.91), (1.5, 2.0001, " there.", None)]
    segments = [
        TimedSegment(1.23456, 2.0001, "Alice", "Hello there.", -0.25, 1.1, words),
        timed("Hi.", 3, 3.5, "Bob"),
    ]
    path = tmp_path / "t.json"
    write_timed_json(path, segments, "en")
    data = json.loads(path.read_text())
    assert set(data) == {"text", "language", "segments"}
    assert data["text"] == "Hello there. Hi."
    assert data["language"] == "en"
    first = data["segments"][0]
    assert set(first) == {"id", "start", "end", "text", "speaker", "avg_logprob", "compression_ratio", "words"}
    assert (first["id"], first["start"], first["end"], first["speaker"]) == (0, 1.235, 2.0, "Alice")
    assert set(first["words"][0]) == {"word", "start", "end", "probability", "speaker"}
    assert first["words"][0] == {"word": " Hello", "start": 1.235, "end": 1.5, "probability": 0.91, "speaker": "Alice"}
    assert first["words"][1]["probability"] is None
    for segment in data["segments"]:
        assert "".join(word["word"] for word in segment["words"]).strip() == segment["text"]
    assert data["segments"][1]["id"] == 1


def test_srt_prefixes_speaker_only_on_change(tmp_path):
    cues = [Cue(0, 1, "Alice", ["One."]), Cue(1, 2, "Alice", ["Two,", "lines."]), Cue(2, 3, "Bob", ["Three."])]
    path = tmp_path / "t.srt"
    write_srt(path, cues)
    assert path.read_text() == (
        "1\n00:00:00,000 --> 00:00:01,000\nAlice: One.\n\n"
        "2\n00:00:01,000 --> 00:00:02,000\nTwo,\nlines.\n\n"
        "3\n00:00:02,000 --> 00:00:03,000\nBob: Three.\n"
    )


def test_vtt_voice_tags_and_escaping(tmp_path):
    cues = [Cue(0, 1.5, "Alice", ["a < b & c"]), Cue(2, 3, "Bob", ["Hi."])]
    path = tmp_path / "t.vtt"
    write_vtt(path, cues)
    text = path.read_text()
    assert text.startswith("WEBVTT\n\n")
    assert "00:00:00.000 --> 00:00:01.500\n<v Alice>a &lt; b &amp; c\n" in text
    assert "<v Bob>Hi." in text
