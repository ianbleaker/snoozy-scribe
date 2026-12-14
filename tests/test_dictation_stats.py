"""Dictation's serving-stats records (#168): one stt record per clip and a
cleanup record when cleanup ran, none without a client."""

import numpy as np
import pytest

from snoozy_scribe.dictation import pipeline
from snoozy_scribe.dictation.cleanup import CleanupUnavailable
from snoozy_scribe.server import stats
from snoozy_scribe.server.stats import StatsStore


class StubCleaner:
    model = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
    last_stats = None

    def clean(self, raw, terms, app_context=None):
        self.last_stats = {
            "prompt_tokens": 120,
            "cached_tokens": 100,
            "generation_tokens": 8,
            "prompt_tps": 900.0,
            "generation_tps": 80.0,
        }
        return raw.capitalize() + ".", False


@pytest.fixture
def store(tmp_path, monkeypatch):
    store = StatsStore(tmp_path / "requests.jsonl")
    monkeypatch.setattr(stats, "store", lambda: store)
    monkeypatch.setattr(pipeline, "transcribe_clip", lambda audio, vocabs, settings, speech: "hello there")
    return store


SETTINGS = pipeline.PipelineSettings(
    speech_model="mlx-community/whisper-large-v3-turbo-asr-fp16",
    language=None,
    hallucination_patterns=[],
    inline_fillers={},
    filler_preambles={},
    vad_min_silence_ms=0,
    vad_min_speech_ms=0,
)


# transcribe_clip is stubbed, so the client is never called.
SPEECH = object()


def test_records_stt_and_cleanup(store):
    audio = np.zeros(32000, dtype=np.float32)
    result = pipeline.transcribe_and_clean(audio, [], SETTINGS, SPEECH, StubCleaner(), client="Scribe dictation", remote=False)
    assert result == ("hello there", "Hello there.", False)
    stt, cleanup = store.load()
    assert (stt["role"], stt["model"], stt["audio_s"], stt["client"]) == (
        "stt",
        "mlx-community/whisper-large-v3-turbo-asr-fp16",
        2.0,
        "Scribe dictation",
    )
    assert stt["endpoint"] == "dictation" and stt["status"] == 200 and stt["remote"] is False
    assert cleanup["role"] == "cleanup" and cleanup["model"] == "mlx-community/Qwen3-4B-Instruct-2507-4bit"
    assert (cleanup["prompt_tokens"], cleanup["completion_tokens"]) == (120, 8)
    assert cleanup["cached_tokens"] == 100
    assert (cleanup["prefill_tok_s"], cleanup["decode_tok_s"]) == (900.0, 80.0)


def test_no_client_no_records(store):
    pipeline.transcribe_and_clean(np.zeros(16000, dtype=np.float32), [], SETTINGS, SPEECH, StubCleaner())
    assert store.load() == []


def test_no_cleanup_record_without_cleaner(store):
    pipeline.transcribe_and_clean(np.zeros(16000, dtype=np.float32), [], SETTINGS, SPEECH, None, client="x")
    assert [r["role"] for r in store.load()] == ["stt"]


class DownCleaner:
    def clean(self, raw, terms, app_context=None):
        raise CleanupUnavailable("engine down")


def test_unavailable_cleanup_yields_raw_and_no_cleanup_record(store):
    calls = []
    result = pipeline.transcribe_and_clean(
        np.zeros(16000, dtype=np.float32),
        [],
        SETTINGS,
        SPEECH,
        DownCleaner(),
        client="x",
        on_cleanup_unavailable=lambda: calls.append(1),
    )
    assert result == ("hello there", "hello there", True)
    assert calls == [1]
    assert [r["role"] for r in store.load()] == ["stt"]
