"""SpeechClient as a transcription client to a pool engine (#204), with a
fake pool and httpx.MockTransport (no engine child): the request it sends,
the detected language, the one retry, and the WAV it encodes."""

from __future__ import annotations

import io
import wave

import httpx
import numpy as np
import pytest

from snoozy_scribe.dictation.speech import SpeechClient, SpeechUnavailable, wav_bytes
from snoozy_scribe.server.pool import SCRIBE, SCRIBE_STT, PoolError


class FakeLease:
    base_url = "http://engine.test"

    def __init__(self):
        self.loads = []
        self.released = 0

    def load_done(self, ok):
        self.loads.append(ok)

    def release(self):
        self.released += 1


class FakePool:
    def __init__(self, fail_first=0):
        self.acquired = []
        self.leases = []
        self.fail_first = fail_first

    def acquire(self, model, role, priority):
        self.acquired.append((model, role, priority))
        if len(self.acquired) <= self.fail_first:
            raise PoolError("no room")
        lease = FakeLease()
        self.leases.append(lease)
        return lease


def make(replies, fail_first=0):
    """A client whose engine answers `replies` in turn: (status, json)."""
    sent = []
    answers = iter(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        status, body = next(answers)
        return httpx.Response(status, json=body)

    pool = FakePool(fail_first)
    return SpeechClient(pool, "org/whisper", transport=httpx.MockTransport(handler)), pool, sent


def fields(request: httpx.Request) -> dict[str, str]:
    """The multipart form's plain fields."""
    body = request.read().decode("latin-1")
    out = {}
    for part in body.split("--" + request.headers["content-type"].split("boundary=")[1]):
        if 'name="' not in part or "filename=" in part:
            continue
        name = part.split('name="', 1)[1].split('"', 1)[0]
        out[name] = part.split("\r\n\r\n", 1)[1].rstrip("\r\n")
    return out


AUDIO = np.zeros(1600, dtype=np.float32)


def test_request_shape_with_prompt_and_language():
    speech, pool, sent = make([(200, {"text": " Hello. ", "language": "en"})])
    assert speech.transcribe(AUDIO, "Daya, Quorra.", "en") == ("Hello.", "en")
    assert pool.acquired == [("org/whisper", SCRIBE_STT, SCRIBE)]
    assert str(sent[0].url) == "http://engine.test/v1/audio/transcriptions"
    assert fields(sent[0]) == {
        "model": "org/whisper",
        "response_format": "verbose_json",
        "prompt": "Daya, Quorra.",
        "language": "en",
    }
    assert b'filename="clip.wav"' in sent[0].content
    assert pool.leases[0].loads == [True] and pool.leases[0].released == 1


def test_prompt_and_language_left_out_when_unset():
    speech, _pool, sent = make([(200, {"text": "Hallo.", "language": "DE"})])
    assert speech.transcribe(AUDIO, None, None) == ("Hallo.", "de")
    assert fields(sent[0]) == {"model": "org/whisper", "response_format": "verbose_json"}


def test_missing_language_gives_none():
    speech, _pool, _sent = make([(200, {"text": "Hello."})])
    assert speech.transcribe(AUDIO, None, None) == ("Hello.", None)


def test_one_5xx_then_success_retries():
    speech, pool, _sent = make([(500, {"error": "boom"}), (200, {"text": "Hi.", "language": "en"})])
    assert speech.transcribe(AUDIO, None, None) == ("Hi.", "en")
    assert len(pool.acquired) == 2
    assert [lease.loads for lease in pool.leases] == [[False], [True]]
    assert all(lease.released == 1 for lease in pool.leases)


def test_two_5xx_raise_speech_unavailable():
    speech, pool, _sent = make([(500, {}), (503, {})])
    with pytest.raises(SpeechUnavailable):
        speech.transcribe(AUDIO, None, None)
    assert len(pool.acquired) == 2


def test_4xx_raises_at_once():
    speech, pool, _sent = make([(400, {"error": "bad"})])
    with pytest.raises(SpeechUnavailable):
        speech.transcribe(AUDIO, None, None)
    assert len(pool.acquired) == 1


def test_pool_error_on_first_acquire_is_retried():
    speech, pool, _sent = make([(200, {"text": "Hi."})], fail_first=1)
    assert speech.transcribe(AUDIO, None, None) == ("Hi.", None)
    assert len(pool.acquired) == 2


def test_transport_error_twice_raises_chained():
    def handler(request):
        raise httpx.ConnectError("refused")

    pool = FakePool()
    speech = SpeechClient(pool, "org/whisper", transport=httpx.MockTransport(handler))
    with pytest.raises(SpeechUnavailable) as raised:
        speech.transcribe(AUDIO, None, None)
    assert isinstance(raised.value.__cause__, httpx.ConnectError)
    assert [lease.loads for lease in pool.leases] == [[False], [False]]


def test_wav_bytes_is_16k_mono_16_bit_and_clipped():
    data = wav_bytes(np.array([0.0, 2.0, -2.0], dtype=np.float32))
    with wave.open(io.BytesIO(data)) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        frames = np.frombuffer(wav.readframes(3), dtype="<i2")
    assert frames.tolist() == [0, 32767, -32767]
