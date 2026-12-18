"""transcript_cleanup's per-line guards and reply handling (#199)."""

from collections import Counter

import pytest

from snoozy_scribe.transcript_cleanup import STAT_KEYS, apply_reply, deletes_only_fillers_or_repeats

MIN_SIMILARITY = 0.8
MAX_DROP_WORDS = 6


def _apply(items, reply):
    stats = Counter({key: 0 for key in STAT_KEYS})
    return apply_reply(items, reply, MIN_SIMILARITY, MAX_DROP_WORDS, stats), stats


@pytest.mark.parametrize(
    "original,new",
    [
        ("Uh, yeah.", "Yeah."),
        ("Yeah. Yeah.", "Yeah."),
        ("mmmm Okay.", "Okay."),
        ("let me let me back up", "let me back up"),
    ],
)
def test_filler_or_repeat_deletion_accepted_on_short_lines(original, new):
    assert deletes_only_fillers_or_repeats(original, new)
    results, stats = _apply([(1, "Mason", original)], {1: new})
    assert results == [new]
    assert stats["rewritten"] == 1 and stats["guard_fallbacks"] == 0


@pytest.mark.parametrize(
    "original,new",
    [
        ("I am here.", "here."),
        ("sort of kind of", "sort of"),
        ("Uh-huh.", "Huh."),
        ("Mm-hmm, okay.", "okay."),
    ],
)
def test_other_short_line_edits_still_rejected(original, new):
    assert not deletes_only_fillers_or_repeats(original, new)
    results, stats = _apply([(1, "Mason", original)], {1: new})
    assert results == [original]
    assert stats["guard_fallbacks"] == 1


def test_long_line_like_deletion_still_accepted():
    original = (
        "So we went down to the cellar and there was like a whole pile of old maps "
        "on the table, and I think one of them showed the tower, so we grabbed it "
        "and ran back up the stairs before the guards came."
    )
    new = original.replace("there was like a whole", "there was a whole")
    assert len(original.split()) >= 40
    assert not deletes_only_fillers_or_repeats(original, new)
    results, stats = _apply([(1, "Mason", original)], {1: new})
    assert results == [new]
    assert stats["rewritten"] == 1


def test_another_speakers_name_prefix_is_stripped():
    items = [(1, "Ian", "So, um, where were we?"), (2, "Mason", "Okay.")]
    results, stats = _apply(items, {2: "Ian: Okay."})
    assert results == ["So, um, where were we?", "Okay."]
    assert stats["guard_fallbacks"] == 0


def test_prefix_in_the_original_is_kept():
    items = [(1, "Ian", "Note: we start at six.")]
    results, _ = _apply(items + [(2, "Note", "Fine.")], {1: "Note: we start at six."})
    assert results[0] == "Note: we start at six."


def test_shifted_reply_is_realigned():
    """The recorded Qwen4 pattern: from reply 2 on, each line carries the next item's text."""
    items = [
        (1, "Ian", "Okay, so, um, we head into the tower."),
        (2, "Mason", "I check the door for traps before anyone touches it."),
        (3, "Daya", "Uh, I light a torch and look up the stairs."),
        (4, "Mason", "Um, roll for perception, everyone."),
        (5, "Ian", "That's, uh, a fourteen."),
    ]
    reply = {
        1: "Okay, so, we head into the tower.",
        2: "Daya: I light a torch and look up the stairs.",
        3: "Roll for perception, everyone.",
        4: "That's a fourteen.",
    }
    results, stats = _apply(items, reply)
    assert results == [
        "Okay, so, we head into the tower.",
        "I check the door for traps before anyone touches it.",
        "I light a torch and look up the stairs.",
        "Roll for perception, everyone.",
        "That's a fourteen.",
    ]
    assert stats["realigned"] == 3
    assert stats["rewritten"] == 4
    assert stats["guard_fallbacks"] == 1


def test_drop_is_never_moved():
    items = [(1, "Ian", "Hmm."), (2, "Mason", "Mm.")]
    results, stats = _apply(items, {1: "Something else entirely here.", 2: None})
    assert results == ["Hmm.", None]
    assert stats["realigned"] == 0 and stats["guard_fallbacks"] == 1


def test_ambiguous_shift_is_not_realigned():
    items = [(1, "Ian", "Yeah."), (2, "Mason", "A long unrelated sentence about maps."), (3, "Daya", "Yeah.")]
    results, stats = _apply(items, {2: "Yeah."})
    assert results == ["Yeah.", "A long unrelated sentence about maps.", "Yeah."]
    assert stats["realigned"] == 0
