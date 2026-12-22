"""merge_tracks and its line classifiers (laughter, garbled decodes)."""

import re
from datetime import datetime, timedelta

import pytest

from snoozy_scribe.transcript_format import LAUGHTER_MARKER
from snoozy_scribe.transcription.merge import LAUGHTER_SPEAKER, is_laughter, looks_garbled, merge_tracks

BASE = datetime(2000, 1, 1)
CLEAN = (1.0, -0.2)  # compression ratio, avg logprob well inside the thresholds


def seg(start, end, text, compression_ratio=CLEAN[0], avg_logprob=CLEAN[1], words=()):
    return (start, end, text, compression_ratio, avg_logprob, words)


def at(seconds):
    return BASE + timedelta(seconds=seconds)


def merge(transcripts, **kwargs):
    kwargs.setdefault("merge_gap_seconds", 1.0)
    kwargs.setdefault("filler_words", [])
    return merge_tracks(BASE, transcripts, **kwargs)


@pytest.mark.parametrize(
    "text", ["Ha ha ha.", "hehehehe", "lol", "(laughs)", "[Laughter]", "*chuckles*", "Ahahaha!"]
)
def test_is_laughter_true(text):
    assert is_laughter(text)


@pytest.mark.parametrize("text", ["That was funny, ha ha.", "Hello.", "", "...", "laughing stock"])
def test_is_laughter_false(text):
    assert not is_laughter(text)


@pytest.mark.parametrize("text", ["bad � decode", "привет 你好", "abra제"])
def test_looks_garbled_true(text):
    assert looks_garbled(text)


@pytest.mark.parametrize("text", ["Plain English.", "Say привет to them", "日本語のテキスト", "Café au lait"])
def test_looks_garbled_false(text):
    assert not looks_garbled(text)


def test_gap_merge_joins_close_same_speaker_segments():
    merged, flagged, stats, labels, pruned, _ = merge(
        {"alice": [seg(0, 1, "Hello there."), seg(1.5, 2.5, "How are you?"), seg(5, 6, "Later.")]}
    )
    assert merged == [(at(0), "alice", "Hello there. How are you?"), (at(5), "alice", "Later.")]
    assert flagged == [] and pruned == [] and labels == set()
    assert stats["segments_total"] == 3


def test_filler_dropped_and_pruned():
    merged, _, stats, _, pruned, _ = merge(
        {"alice": [seg(0, 1, "Um."), seg(3, 4, "Right then.")]}, filler_words=["um"]
    )
    assert merged == [(at(3), "alice", "Right then.")]
    assert pruned == [(at(0), "alice", "(filler) Um.")]
    assert stats["filler_dropped"] == 1


def test_repeat_and_empty_segments_dropped():
    merged, _, stats, _, _, _ = merge({"alice": [seg(0, 1, "Okay."), seg(1.2, 2, "okay"), seg(3, 4, "...")]})
    assert merged == [(at(0), "alice", "Okay.")]
    assert stats["repeat_deduped"] == 1
    assert stats["empty_dropped"] == 1


def test_backchannel_over_other_speech_is_crosstalk():
    transcripts = {
        "alice": [seg(0, 5, "So I was walking down the road and saw a thing")],
        "bob": [seg(2, 2.5, "Yeah."), seg(3, 3.5, "Yeah?"), seg(10, 10.5, "Nice.")],
    }
    merged, _, stats, _, pruned, _ = merge(transcripts, backchannel_phrases=["yeah", "nice"], merge_gap_seconds=0.1)
    assert (at(3), "bob", "Yeah?") in merged
    assert (at(10), "bob", "Nice.") in merged
    assert pruned == [(at(2), "bob", "(crosstalk) Yeah.")]
    assert stats["crosstalk_dropped"] == 1


def test_multi_speaker_laughter_collapses_to_table():
    transcripts = {"alice": [seg(0, 1, "Haha.")], "bob": [seg(0.5, 1.5, "(laughs)")], "carol": [seg(30, 31, "lol")]}
    merged, _, stats, labels, pruned, _ = merge(transcripts)
    assert merged == [(at(0), LAUGHTER_SPEAKER, LAUGHTER_MARKER)]
    assert LAUGHTER_SPEAKER in labels
    assert pruned == [
        (at(0), "alice", "(laughter-run) Haha."),
        (at(0.5), "bob", "(laughter-run) (laughs)"),
        (at(30), "carol", "(laughter) lol"),
    ]
    assert stats["laughter_runs_collapsed"] == 1
    assert stats["laughter_dropped"] == 3


def test_laughter_kept_when_collapse_disabled():
    merged, _, _, _, _, _ = merge({"alice": [seg(0, 1, "Haha.")]}, collapse_laughter=False)
    assert merged == [(at(0), "alice", "Haha.")]


@pytest.mark.parametrize("placeholders", [False, True])
def test_garbled_line_flagged(placeholders):
    transcripts = {"alice": [seg(0, 1, "Before."), seg(1.2, 2, "привет 你好"), seg(2.2, 3, "After.")]}
    merged, flagged, stats, _, _, _ = merge(transcripts, include_inaudible_placeholders=placeholders)
    expected = [(at(0), "alice", "Before.")]
    if placeholders:
        expected.append((at(1.2), "alice", "!! [inaudible]"))
    expected.append((at(2.2), "alice", "After."))
    assert merged == expected
    assert flagged == [(at(1.2), "alice", "привет 你好")]
    assert stats["flagged_for_review"] == 1


def test_threshold_flags_low_confidence_and_high_ratio():
    transcripts = {"alice": [seg(0, 1, "Loop text", compression_ratio=3.0), seg(5, 6, "Unsure text", avg_logprob=-2.0)]}
    merged, flagged, stats, _, _, _ = merge(transcripts)
    assert merged == []
    assert [text for _, _, text in flagged] == ["Loop text", "Unsure text"]
    assert stats["flagged_for_review"] == 2


def test_hallucination_patterns_stripped():
    patterns = [re.compile(r"Thanks? (you )?for watching[.!]?", re.IGNORECASE)]
    transcripts = {"alice": [seg(0, 1, "Thanks for watching!"), seg(5, 6, "Hello. Thanks for watching!")]}
    merged, _, stats, _, _, _ = merge(transcripts, hallucination_patterns=patterns)
    assert merged == [(at(5), "alice", "Hello.")]
    assert stats["hallucination_stripped"] == 2


def test_shared_mic_span_labels_and_never_merges():
    transcripts = {"alice": [seg(0, 1, "Solo."), seg(10, 11, "First."), seg(11.2, 12, "Second.")]}
    merged, _, _, labels, _, _ = merge(transcripts, shared_spans={"alice": [(10.0, float("inf"), "Ann/Bea")]})
    assert merged == [
        (at(0), "alice", "Solo."),
        (at(10), "Ann/Bea", "First."),
        (at(11.2), "Ann/Bea", "Second."),
    ]
    assert labels == {"Ann/Bea"}


def test_repetition_collapsed_without_flagging():
    text = " ".join(["no"] * 8)
    merged, flagged, stats, _, _, _ = merge({"alice": [seg(0, 1, text)]})
    assert merged == [(at(0), "alice", "no")]
    assert flagged == []
    assert stats["repetition_collapsed"] == 1


def test_timed_segments_stay_separate_when_lines_merge():
    words = ((0.0, 0.5, " Hello", 0.9), (0.5, 1.0, " there.", 0.8))
    transcripts = {"alice": [seg(0, 1, "Hello there.", words=words), seg(1.2, 2, "Again.")]}
    merged, _, _, _, _, timed = merge(transcripts)
    assert merged == [(at(0), "alice", "Hello there. Again.")]
    assert [(t.start, t.end, t.speaker, t.text) for t in timed] == [
        (0, 1, "alice", "Hello there."),
        (1.2, 2, "alice", "Again."),
    ]
    assert timed[0].words == list(words)
    assert timed[1].words == [(1.2, 1.2, " Again.", None)]


def test_timed_segments_skip_filler_flagged_and_laughter():
    transcripts = {
        "alice": [seg(0, 1, "Um."), seg(5, 6, "Loop text", compression_ratio=3.0), seg(10, 11, "Haha.")],
    }
    *_, timed = merge(transcripts, filler_words=["um"])
    assert timed == []


def test_timed_segment_carries_shared_mic_label():
    transcripts = {"alice": [seg(10, 11, "First.")]}
    *_, timed = merge(transcripts, shared_spans={"alice": [(10.0, float("inf"), "Ann/Bea")]})
    assert [(t.speaker, t.text) for t in timed] == [("Ann/Bea", "First.")]


def test_timed_segment_text_drops_bleed_marker():
    words = ((0.0, 1.0, " Hello.", 0.9),)
    transcripts = {"bob": [seg(0, 1, "[possible bleed: Alice] Hello.", words=words)]}
    merged, *_, timed = merge(transcripts)
    assert merged == [(at(0), "bob", "[possible bleed: Alice] Hello.")]
    assert timed[0].text == "Hello."
    assert timed[0].words == [(0.0, 1.0, " Hello.", 0.9)]
