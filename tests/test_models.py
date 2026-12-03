"""models.dictation_models: which Whisper and cleanup repos dictation loads."""

from snoozy_scribe.local_llm import DEFAULT_CLEANUP_MODEL
from snoozy_scribe.models import DEFAULT_WHISPER_MODEL, WHISPER_CHOICES, dictation_models


def test_default_whisper_is_a_choice():
    assert DEFAULT_WHISPER_MODEL in [repo for _label, repo in WHISPER_CHOICES]


def test_section_override_wins():
    config = {"whisper_model": "top/model", "dictation": {"whisper_model": "section/model"}}
    assert dictation_models(config)[0] == "section/model"


def test_top_level_fallback():
    assert dictation_models({"whisper_model": "top/model", "dictation": {}})[0] == "top/model"


def test_defaults_when_unset():
    assert dictation_models({}) == (DEFAULT_WHISPER_MODEL, DEFAULT_CLEANUP_MODEL)


def test_cleanup_off_gives_none():
    assert dictation_models({"dictation": {"cleanup": False, "cleanup_model": "x/y"}})[1] is None


def test_custom_cleanup_model():
    assert dictation_models({"dictation": {"cleanup_model": "custom/llm"}})[1] == "custom/llm"


def test_transcription_model():
    from snoozy_scribe.models import transcription_model

    assert transcription_model({"whisper_model": "a/b"}) == "a/b"
    assert transcription_model({}) == DEFAULT_WHISPER_MODEL
