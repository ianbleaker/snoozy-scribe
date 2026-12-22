"""--shared-mic and --output-format parsing."""

import pytest

from snoozy_scribe.transcription.common import TranscriptionError
from snoozy_scribe.transcription.settings import parse_output_formats, parse_shared_mic


def test_parse_shared_mic_with_end():
    assert parse_shared_mic("alice@00:10:00-01:00:30=Ann, Bea") == ("alice", 600.0, 3630.0, "Ann/Bea")


def test_parse_shared_mic_open_ended():
    assert parse_shared_mic(" alice @00:00:05=Ann,Bea,Cy") == ("alice", 5.0, float("inf"), "Ann/Bea/Cy")


@pytest.mark.parametrize(
    "value,message",
    [
        ("bad", "--shared-mic 'bad' must look like USERNAME@START[-END]=NAME1,NAME2"),
        ("alice@00:00:00=Ann", "--shared-mic 'alice@00:00:00=Ann' needs a track name and at least two non-empty names"),
        ("@00:00:00=Ann,Bea", "--shared-mic '@00:00:00=Ann,Bea' needs a track name and at least two non-empty names"),
        ("alice@00:00:00=Ann,", "--shared-mic 'alice@00:00:00=Ann,' needs a track name and at least two non-empty names"),
        ("alice@1:2=Ann,Bea", "invalid --shared-mic time in 'alice@1:2=Ann,Bea': expected HH:MM:SS, got '1:2'"),
        ("alice@00:00:xx=Ann,Bea", "invalid --shared-mic time in 'alice@00:00:xx=Ann,Bea': expected HH:MM:SS, got '00:00:xx'"),
        ("alice@00:10:00-00:05:00=Ann,Bea", "--shared-mic 'alice@00:10:00-00:05:00=Ann,Bea' ends before it starts"),
    ],
)
def test_parse_shared_mic_errors(value, message):
    with pytest.raises(TranscriptionError) as exc:
        parse_shared_mic(value)
    assert str(exc.value) == message


@pytest.mark.parametrize(
    "value,expected",
    [
        ("json,SRT", ("json", "srt")),
        ("all", ("json", "srt", "vtt")),
        ("md", ()),
        (["vtt", "json"], ("json", "vtt")),
        (" vtt , json,vtt ", ("json", "vtt")),
        ([], ()),
    ],
)
def test_parse_output_formats(value, expected):
    assert parse_output_formats(value) == expected


def test_parse_output_formats_rejects_unknown():
    with pytest.raises(ValueError, match="'pdf'.*json, srt, vtt, all, md"):
        parse_output_formats("json,pdf")
