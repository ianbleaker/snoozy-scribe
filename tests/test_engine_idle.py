"""The warm-up request builders a pinned model loads with, and the pool's
idle rule (#165)."""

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
    messages = [{"role": "system", "content": "Clean this."}, {"role": "user", "content": "hi"}]
    assert warmup_request("cleanup", "org/llm", [], messages)["json"]["messages"] == messages


# --- the pool's idle rule (#165) ---------------------------------------------

from snoozy_scribe.server.pool import idle_expired  # noqa: E402


def test_idle_expired_after_the_timeout():
    assert idle_expired(1000.0, False, 300.0, 600.0)
    assert not idle_expired(1000.0, False, 500.0, 600.0)


def test_busy_never_expires():
    assert not idle_expired(1e9, True, 0.0, 60.0)


def test_no_timeout_never_expires():
    assert not idle_expired(1e9, False, 0.0, None)
