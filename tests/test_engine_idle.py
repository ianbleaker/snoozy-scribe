"""The warm-up request builders a pinned model loads with (#165)."""

import io
import wave

from snoozy_scribe.server.engine import silent_wav, warmup_request


def test_silent_wav_is_half_a_second_of_16k_mono():
    with wave.open(io.BytesIO(silent_wav()), "rb") as clip:
        assert (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) == (1, 2, 16000)
        assert clip.getnframes() == 8000
        assert set(clip.readframes(8000)) == {0}


def test_warmup_requests():
    chat = warmup_request("chat", "org/chat", [])
    assert chat == {
        "method": "POST",
        "path": "/v1/chat/completions",
        "json": {"model": "org/chat", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1},
    }
    stt = warmup_request("stt", "org/stt", [])
    assert stt["path"] == "/v1/audio/transcriptions" and stt["data"] == {"model": "org/stt"}
    name, data, content_type = stt["files"]["file"]
    assert data == silent_wav() and content_type == "audio/wav"
    assert warmup_request("tts", "org/tts", ["casual_male", "x"])["json"] == {
        "model": "org/tts",
        "input": "Hi",
        "voice": "casual_male",
    }
    assert "voice" not in warmup_request("tts", "org/tts", [])["json"]
