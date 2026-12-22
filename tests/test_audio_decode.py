"""audio_decode: an uploaded clip's length for stats, and video input."""

import io
import shutil
import subprocess
import wave

import numpy as np
import pytest

from snoozy_scribe.audio_decode import av_decode_mono16k, probe_duration_bytes
from snoozy_scribe.audio_input import InputError


def wav_bytes(seconds: float, rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(np.zeros(int(rate * seconds), dtype=np.int16).tobytes())
    return buffer.getvalue()


def test_one_second_wav():
    assert abs(probe_duration_bytes(wav_bytes(1.0), ".wav") - 1.0) < 0.01
    assert abs(probe_duration_bytes(wav_bytes(1.0)) - 1.0) < 0.01


def test_garbage_is_none():
    assert probe_duration_bytes(b"not audio at all", ".wav") is None
    assert probe_duration_bytes(b"") is None


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg to build the clip")


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


@needs_ffmpeg
def test_video_without_audio_track_is_an_input_error(tmp_path):
    clip = tmp_path / "silent.mov"
    _ffmpeg("-f", "lavfi", "-i", "color=c=black:s=64x64:d=1", "-c:v", "h264_videotoolbox", str(clip))
    with pytest.raises(InputError, match="no audio track"):
        av_decode_mono16k(clip)


@needs_ffmpeg
def test_video_audio_track_decodes(tmp_path):
    clip = tmp_path / "tone.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "color=c=black:s=64x64:d=1",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
        "-c:v", "h264_videotoolbox", "-c:a", "aac", "-shortest", str(clip),
    )
    samples = av_decode_mono16k(clip)
    assert abs(len(samples) - 16000) < 1600
