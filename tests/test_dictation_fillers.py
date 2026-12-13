"""Dictation's filler preamble and inline fillers follow the clip's language (#159)."""

import numpy as np
import pytest

from snoozy_scribe.config import per_language
from snoozy_scribe.dictation import pipeline
from snoozy_scribe.dictation.recorder import SAMPLE_RATE

EN_PREAMBLE = "Um, uh, so, I think we should, uh, hmm, go."
DE_PREAMBLE = "Äh, ähm, also, ich glaube, wir sollten, äh, hm, gehen."


def _settings(language):
    return pipeline.PipelineSettings(
        whisper_model_dir="/models/whisper",
        language=language,
        hallucination_patterns=[],
        inline_fillers=per_language({}, "inline_fillers"),
        filler_preambles=per_language({}, "filler_preambles"),
        vad_min_silence_ms=0,
        vad_min_speech_ms=0,
    )


@pytest.fixture
def whisper(monkeypatch):
    """Stub Whisper: returns `whisper.text` with `whisper.language` and
    records the initial_prompt it was given."""

    class Stub:
        text = ""
        language = "en"
        prompt = "unset"

        def transcribe(self, audio, **kwargs):
            self.prompt = kwargs.get("initial_prompt")
            return {"text": self.text, "language": self.language}

    stub = Stub()
    monkeypatch.setattr(pipeline, "_has_speech", lambda audio, settings: True)
    monkeypatch.setattr(pipeline.mlx_whisper, "transcribe", stub.transcribe)
    return stub


def _run(whisper, language, text, detected="en", vocabs=()):
    whisper.text, whisper.language = text, detected
    clip = np.zeros(SAMPLE_RATE, dtype=np.float32)
    return pipeline.transcribe_clip(clip, list(vocabs), _settings(language))


def test_german_keeps_er_and_gets_german_preamble(whisper):
    text = "Ich weiß nicht, ob er kommt morgen."
    assert _run(whisper, "de", text, detected="de") == text
    assert whisper.prompt == DE_PREAMBLE


def test_english_strips_fillers_with_english_preamble(whisper):
    assert _run(whisper, "en", "Um, so er we go") == "So we go"
    assert whisper.prompt == EN_PREAMBLE


def test_auto_detect_has_no_preamble_and_uses_detected_fillers(whisper):
    assert _run(whisper, None, "Ich glaube, äh, er kommt.", detected="de") == "Ich glaube, er kommt."
    assert whisper.prompt is None


def test_language_without_entry_is_left_alone(whisper):
    text = "Euh, je pense, er, que oui."
    assert _run(whisper, "fr", text, detected="fr") == text
    assert whisper.prompt is None


def test_prompt_is_preamble_then_vocabulary(whisper):
    vocabs = [{"Snoozy": {"misheard_as": [], "fields": {}}, "Scribe": {"misheard_as": [], "fields": {}}}]
    _run(whisper, "en", "hello", vocabs=vocabs)
    assert whisper.prompt == f"{EN_PREAMBLE} Snoozy, Scribe"
