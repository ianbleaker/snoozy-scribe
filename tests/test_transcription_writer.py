"""write_transcript: frontmatter, line format and companion files."""

from datetime import datetime, timedelta, timezone

import pytest
import yaml

from snoozy_scribe.transcription.writer import write_transcript

START = datetime(2025, 12, 5, 7, 38, tzinfo=timezone.utc)
BASE = datetime(2000, 1, 1)
TS = "%H:%M:%S"
LINE = "[{timestamp}] {speaker}: {text}"
STATS = {"segments_total": 3, "flagged_for_review": 1}


def at(seconds):
    return BASE + timedelta(seconds=seconds)


def write(tmp_path, merged, flagged=(), pruned=(), **kwargs):
    return write_transcript(
        list(merged), list(flagged), list(pruned), "My Test: Recording", tmp_path, TS, LINE, STATS, START, **kwargs
    )


def test_main_file_frontmatter_and_lines(tmp_path):
    path = write(tmp_path, [(at(3), "Alice", "Hello."), (at(65), "Bob", "Hi.")])
    assert path == tmp_path / "my-test-recording.md"
    text = path.read_text()
    _, front, body = text.split("---\n", 2)
    assert yaml.safe_load(front) == {
        "date": "2025-12-05",
        "title": "My Test: Recording",
        "speakers": ["Alice", "Bob"],
        "pruning": STATS,
    }
    assert body == "\n[00:00:03] Alice: Hello.\n[00:01:05] Bob: Hi.\n"


def test_companion_files_written_then_removed(tmp_path):
    write(tmp_path, [(at(0), "Alice", "Hi.")], flagged=[(at(1), "Alice", "garbled")], pruned=[(at(2), "Bob", "(filler) Um.")])
    assert (tmp_path / "my-test-recording.errors.md").read_text() == "[00:00:01] Alice: garbled\n"
    assert (tmp_path / "my-test-recording.pruned.md").read_text() == "[00:00:02] Bob: (filler) Um.\n"

    write(tmp_path, [(at(0), "Alice", "Hi.")])
    assert not (tmp_path / "my-test-recording.errors.md").exists()
    assert not (tmp_path / "my-test-recording.pruned.md").exists()


def test_output_name_and_suffix(tmp_path):
    path = write(tmp_path, [(at(0), "Alice", "Hi.")], filename_suffix="-test", output_name="Other Name!")
    assert path == tmp_path / "other-name-test.md"
    assert "title: 'My Test: Recording'" in path.read_text()


def test_unknown_line_placeholder_raises(tmp_path):
    with pytest.raises(ValueError, match="unknown placeholder"):
        write_transcript([(at(0), "A", "x")], [], [], "t", tmp_path, TS, "{who}", {}, START)
