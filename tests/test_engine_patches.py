"""engine_patches: a client's prompt reaches Whisper as initial_prompt (#154)."""

from types import SimpleNamespace

from snoozy_scribe.server import engine_patches


class Whisper:
    def generate(self, audio, *, language=None, initial_prompt=None, **decode_options):
        pass


class PromptModel:
    def generate(self, audio, *, prompt=None, initial_prompt=None, **kwargs):
        pass


def fake_build(model, request, *, translate):
    # What mlx_vlm does for a **kwargs model that declares no prompt name.
    out = {"language": "de"}
    if request.prompt:
        out["context"] = request.prompt
    return out


def build(model, prompt):
    wrapped = engine_patches.forward_whisper_prompt(fake_build)
    return wrapped(model, SimpleNamespace(prompt=prompt), translate=False)


def test_whisper_gets_initial_prompt_not_context():
    assert build(Whisper(), "Ich habe mit die Lehrerin gesprochen.") == {
        "language": "de",
        "initial_prompt": "Ich habe mit die Lehrerin gesprochen.",
    }


def test_model_declaring_a_prompt_name_is_unchanged():
    assert build(PromptModel(), "hi") == {"language": "de", "context": "hi"}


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
