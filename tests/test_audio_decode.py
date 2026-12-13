"""audio_decode.probe_duration_bytes: an uploaded clip's length for stats."""

import io
import wave

import numpy as np

from snoozy_scribe.audio_decode import probe_duration_bytes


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
