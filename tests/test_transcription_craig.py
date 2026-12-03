"""Craig export manifest parsing and track matching."""

from datetime import datetime, timezone

import pytest

from snoozy_scribe.transcription.craig import match_tracks, parse_manifest

MANIFEST = """Recording abc123

Guild:\t\tTest Guild (1)
Channel:\tGeneral (2)
Requester:\talice#0 (3)
Start time:\t2026-01-27T18:14:03.327Z

Tracks:
\talice#0 (3)
\tbob_b#1234 (4)
"""


def test_parse_manifest(tmp_path):
    (tmp_path / "info.txt").write_text(MANIFEST)
    start, usernames = parse_manifest(tmp_path)
    assert start == datetime(2026, 1, 27, 18, 14, 3, 327000, tzinfo=timezone.utc)
    assert usernames == ["alice", "bob_b"]


@pytest.mark.parametrize("drop,message", [("Start time:", "Start time"), ("Tracks:", "Tracks")])
def test_parse_manifest_missing_section(tmp_path, drop, message):
    (tmp_path / "info.txt").write_text(MANIFEST.replace(drop, "Other:"))
    with pytest.raises(ValueError, match=message):
        parse_manifest(tmp_path)


def test_match_tracks(tmp_path, capsys):
    (tmp_path / "1-alice.flac").write_bytes(b"")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "2-bob_b.m4a").write_bytes(b"")
    (tmp_path / "3-alice2.flac").write_bytes(b"")
    assert match_tracks(tmp_path, ["alice", "bob_b", "carol"]) == {
        "alice": tmp_path / "1-alice.flac",
        "bob_b": tmp_path / "sub" / "2-bob_b.m4a",
    }
    assert "no audio file found for carol" in capsys.readouterr().out
