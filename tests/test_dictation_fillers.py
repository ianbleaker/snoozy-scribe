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
        speech_model="org/whisper",
        language=language,
        hallucination_patterns=[],
        inline_fillers=per_language({}, "inline_fillers"),
        filler_preambles=per_language({}, "filler_preambles"),
        vad_min_silence_ms=0,
        vad_min_speech_ms=0,
    )


class FakeSpeech:
    """A SpeechClient stand-in: returns (`text`, `language`) and records the
    prompt and language it was given."""

    text = ""
    language = "en"
    prompt = "unset"
    sent_language = "unset"

    def transcribe(self, audio, prompt, language):
        self.prompt, self.sent_language = prompt, language
        return self.text, self.language


@pytest.fixture
def whisper(monkeypatch):
    monkeypatch.setattr(pipeline, "_has_speech", lambda audio, settings: True)
    return FakeSpeech()


def _run(whisper, language, text, detected="en", vocabs=()):
    whisper.text, whisper.language = text, detected
    clip = np.zeros(SAMPLE_RATE, dtype=np.float32)
    return pipeline.transcribe_clip(clip, list(vocabs), _settings(language), whisper)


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
    assert whisper.sent_language is None


def test_auto_language_strips_the_detected_languages_fillers(whisper):
    """The engine's detected language picks the filler list (#202, #204)."""
    from snoozy_scribe.text_filters import strip_inline_fillers

    english = per_language({}, "inline_fillers")["en"]
    assert strip_inline_fillers("Um, hello there.", english) == "Hello there."
    assert _run(whisper, None, "Um, hello there.", detected="en") == "Hello there."


def test_configured_language_is_sent(whisper):
    _run(whisper, "de", "Hallo.", detected="de")
    assert whisper.sent_language == "de"


def test_language_without_entry_is_left_alone(whisper):
    text = "Euh, je pense, er, que oui."
    assert _run(whisper, "fr", text, detected="fr") == text
    assert whisper.prompt is None


def test_prompt_is_preamble_then_vocabulary(whisper):
    vocabs = [{"Snoozy": {"misheard_as": [], "fields": {}}, "Scribe": {"misheard_as": [], "fields": {}}}]
    _run(whisper, "en", "hello", vocabs=vocabs)
    assert whisper.prompt == f"{EN_PREAMBLE} Snoozy, Scribe"


def test_whisper_languages_match_mlx_whisper():
    from snoozy_scribe import whisper_stubs  # noqa: F401  (must precede mlx_whisper)
    from mlx_whisper.tokenizer import LANGUAGES

    assert pipeline.whisper_languages() == frozenset(LANGUAGES)


def test_pipeline_does_not_import_mlx():
    """Whisper runs on the engine (#204): the app process loads no MLX."""
    import subprocess
    import sys

    code = "import sys, snoozy_scribe.dictation.pipeline as p; p.whisper_languages(); print(sorted(m for m in sys.modules if m.split('.')[0] in ('mlx', 'mlx_whisper')))"
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=root).stdout
    assert out.strip() == "[]"
