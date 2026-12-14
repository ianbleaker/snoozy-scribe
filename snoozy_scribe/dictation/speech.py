"""Dictation's speech-to-text client to a pool engine (#204).

Whisper runs in an engine child from the model server's pool, the same as
cleanup (#196): one owner of model memory and one stack. `SpeechClient`
reaches the engine through `Pool.acquire` under the SCRIBE_STT owner and
posts to the engine itself, never through the gateway. It asks for
`verbose_json` so the reply carries the detected language, which picks the
filler list on auto language.
"""

from __future__ import annotations

import contextlib
import io
import logging
import wave
from collections.abc import Iterator

import httpx
import numpy as np

from snoozy_scribe.audio_decode import SAMPLE_RATE

# Covers a cold engine start, the model load, and an API clip of up to 300 s.
SPEECH_TIMEOUT = 120.0
# Attempts per transcription: a second acquire restarts a crashed engine.
ATTEMPTS = 2

log = logging.getLogger(__name__)


class SpeechUnavailable(Exception):
    """The speech engine couldn't transcribe the clip (after a retry, or a
    4xx reply at once)."""


def wav_bytes(audio: np.ndarray) -> bytes:
    """`audio` (float samples at SAMPLE_RATE) as a 16-bit mono WAV, clipped."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


class _Retryable(Exception):
    """A 5xx reply: worth one more attempt."""


class SpeechClient:
    """Transcriptions from `model` (a repo id) on an engine in `pool`.
    Thread-safe. `transport` replaces httpx's (tests)."""

    def __init__(
        self,
        pool,
        model: str,
        transport: httpx.BaseTransport | None = None,
        timeout: float = SPEECH_TIMEOUT,
    ) -> None:
        self.pool = pool
        self.model = model
        self._client = httpx.Client(transport=transport, timeout=timeout)

    @classmethod
    @contextlib.contextmanager
    def standalone(cls, model: str, **kwargs) -> Iterator[SpeechClient]:
        """A client on a private pool with no gateway, for callers outside
        the app; its engine stops on exit."""
        from snoozy_scribe.server.pool import Pool

        pool = Pool()
        speech = cls(pool, model, **kwargs)
        try:
            yield speech
        finally:
            speech.close()
            pool.shutdown()

    def close(self) -> None:
        self._client.close()

    def transcribe(self, audio: np.ndarray, prompt: str | None, language: str | None) -> tuple[str, str | None]:
        """`audio`'s text and the language code the engine detected (None if
        it gave none). `prompt` and `language` (None: auto) go to Whisper.
        Retries once on an engine or transport failure or a 5xx; raises
        SpeechUnavailable on the second, or at once on a 4xx."""
        from snoozy_scribe.server.engine import EngineStartError
        from snoozy_scribe.server.pool import PoolError

        data = {"model": self.model, "response_format": "verbose_json"}
        if prompt:
            data["prompt"] = prompt
        if language:
            data["language"] = language
        wav = wav_bytes(audio)
        for attempt in range(1, ATTEMPTS + 1):
            try:
                reply = self._post(data, wav)
            except (PoolError, EngineStartError, httpx.TransportError, _Retryable) as e:
                if attempt == ATTEMPTS:
                    raise SpeechUnavailable(f"The speech model failed: {e}") from e
                log.warning("speech: %s failed (%s); retrying", self.model, e)
                continue
            detected = reply.get("language")
            return (reply.get("text") or "").strip(), detected.lower() if isinstance(detected, str) else None
        raise AssertionError("unreachable")

    def _post(self, data: dict, wav: bytes) -> dict:
        from snoozy_scribe.server.pool import SCRIBE, SCRIBE_STT

        lease = self.pool.acquire(self.model, SCRIBE_STT, SCRIBE)
        try:
            try:
                response = self._client.post(
                    f"{lease.base_url}/v1/audio/transcriptions",
                    data=data,
                    files={"file": ("clip.wav", wav, "audio/wav")},
                )
            except httpx.HTTPError:
                lease.load_done(False)
                raise
            lease.load_done(response.status_code < 400)
            if response.status_code >= 500:
                raise _Retryable(f"the engine answered {response.status_code}: {response.text[:200]}")
            if response.status_code >= 400:
                raise SpeechUnavailable(f"The speech model answered {response.status_code}: {response.text[:200]}")
            return response.json()
        finally:
            lease.release()
