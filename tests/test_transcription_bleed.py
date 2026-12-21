"""dedup_bleed on synthetic loudness envelopes."""

import numpy as np

from snoozy_scribe.transcription.bleed import dedup_bleed

TEXT = "the quick brown fox jumps over"
SEG = (1.0, 2.5, TEXT, 1.0, -0.2, ())


def envelope(seed=0, frames=400):
    return np.random.default_rng(seed).uniform(0.05, 0.5, frames).astype(np.float32)


def run(transcripts, envelopes, show_markers=True):
    return dedup_bleed(
        transcripts,
        envelopes,
        window_start=0.0,
        speaker_names={"alice": "Alice", "bob": "Bob"},
        level_gap_db=10.0,
        min_correlation=0.5,
        text_similarity=0.8,
        max_offset_s=0.5,
        show_markers=show_markers,
        verbose=False,
    )


def test_bleed_pair_drops_quieter_copy():
    loud = envelope()
    transcripts = {"alice": [SEG], "bob": [(1.1, 2.4, TEXT, 1.0, -0.2, ())]}
    deduped, stats = run(transcripts, {"alice": loud, "bob": loud * 0.1})
    assert deduped == {"alice": [SEG], "bob": []}
    assert stats == {"bleed_deduped": 1, "bleed_ambiguous": 0}


def test_ambiguous_pair_kept_with_marker():
    loud = envelope()
    transcripts = {"alice": [SEG], "bob": [(1.1, 2.4, TEXT, 1.0, -0.2, ())]}
    deduped, stats = run(transcripts, {"alice": loud, "bob": loud * 0.9})
    assert deduped["alice"] == [SEG]
    assert deduped["bob"] == [(1.1, 2.4, f"[possible bleed: Alice] {TEXT}", 1.0, -0.2, ())]
    assert stats == {"bleed_deduped": 0, "bleed_ambiguous": 1}


def test_ambiguous_pair_without_markers_unchanged():
    loud = envelope()
    transcripts = {"alice": [SEG], "bob": [(1.1, 2.4, TEXT, 1.0, -0.2, ())]}
    deduped, stats = run(transcripts, {"alice": loud, "bob": loud * 0.9}, show_markers=False)
    assert deduped == transcripts
    assert stats["bleed_ambiguous"] == 1


def test_unrelated_speech_kept():
    transcripts = {"alice": [SEG], "bob": [(1.1, 2.4, "completely different words entirely here", 1.0, -0.2, ())]}
    deduped, stats = run(transcripts, {"alice": envelope(0), "bob": envelope(1) * 0.1})
    assert deduped == transcripts
    assert stats == {"bleed_deduped": 0, "bleed_ambiguous": 0}


def test_silent_quieter_track_means_a_repeat_not_bleed():
    transcripts = {"alice": [SEG], "bob": [(1.1, 2.4, TEXT, 1.0, -0.2, ())]}
    silent = np.full(400, 1e-5, dtype=np.float32)
    deduped, stats = run(transcripts, {"alice": envelope(), "bob": silent})
    assert deduped == transcripts
    assert stats == {"bleed_deduped": 0, "bleed_ambiguous": 0}
