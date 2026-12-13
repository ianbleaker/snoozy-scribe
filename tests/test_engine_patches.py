"""engine_patches: a client's prompt reaches the STT model's own prompt field (#154, #167)."""

from types import SimpleNamespace

import pytest

from snoozy_scribe.server import engine_patches


class Whisper:
    """mlx_audio Whisper from 0.6.9: takes hotwords and folds them into initial_prompt."""

    def generate(self, audio, *, initial_prompt=None, hotwords=None, **decode_options):
        pass


class OldWhisper:
    """A Whisper build from before mlx_audio added hotwords."""

    def generate(self, audio, *, language=None, initial_prompt=None, **decode_options):
        pass


class Qwen3ASR:
    def generate(self, audio, *, system_prompt=None, hotwords=None, **kwargs):
        pass


class PromptModel:
    """Declares prompt and hotwords both, like MOSS or Ming."""

    def generate(self, audio, *, prompt=None, hotwords=None, **kwargs):
        pass


class NoHook:
    def generate(self, audio, **kwargs):
        pass


def fake_build(model, request, *, translate):
    # What mlx_vlm 0.8.4 does: the first declared prompt name, else context
    # for a **kwargs model.
    out = {"language": "de"}
    if request.prompt:
        name = next((n for n in engine_patches.PROMPT_NAMES if n in engine_patches._declared(model.generate)), "context")
        out[name] = request.prompt
    return out


def build(model, prompt, wrapped=None):
    wrapped = wrapped or engine_patches.forward_stt_prompt(fake_build)
    return wrapped(model, SimpleNamespace(prompt=prompt), translate=False)


SENTENCE = "Ich habe mit die Lehrerin gesprochen, Frau Okonkwo."


@pytest.mark.parametrize("model", [Whisper(), Qwen3ASR()])
def test_hotwords_model_gets_the_prompt_as_one_item(model):
    assert build(model, SENTENCE) == {"language": "de", "hotwords": [SENTENCE]}


def test_one_item_reaches_whisper_unchanged():
    merge_hotwords = pytest.importorskip("mlx_audio.stt.utils").merge_hotwords
    hotwords = build(Whisper(), SENTENCE)["hotwords"]
    assert merge_hotwords(None, hotwords) == SENTENCE


def test_old_whisper_gets_initial_prompt():
    assert build(OldWhisper(), SENTENCE) == {"language": "de", "initial_prompt": SENTENCE}


def test_model_declaring_a_prompt_name_gets_it_once():
    assert build(PromptModel(), "hi") == {"language": "de", "prompt": "hi"}


def test_model_without_a_hook_is_unchanged_and_logged_once(capsys):
    wrapped = engine_patches.forward_stt_prompt(fake_build)
    assert build(NoHook(), "hi", wrapped) == {"language": "de", "context": "hi"}
    build(NoHook(), "hi", wrapped)
    assert capsys.readouterr().out.count("NoHook takes no prompt") == 1


def test_no_prompt_is_unchanged():
    assert build(Whisper(), None) == {"language": "de"}
    assert build(Whisper(), "") == {"language": "de"}


def test_apply_wraps_once():
    audio = SimpleNamespace(_build_stt_generate_kwargs=fake_build)
    engine_patches.apply(audio)
    first = audio._build_stt_generate_kwargs
    assert first is not fake_build
    engine_patches.apply(audio)
    assert audio._build_stt_generate_kwargs is first


def test_apply_missing_target_warns_and_continues(capsys):
    engine_patches.apply(SimpleNamespace())
    assert "running unpatched" in capsys.readouterr().out
