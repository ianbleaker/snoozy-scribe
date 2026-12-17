import json

import pytest

from snoozy_scribe import model_library, paths
from snoozy_scribe.model_library import MLX_LM_LAYOUT, OLD_WHISPER, UNKNOWN, Kind, classify

PRE = {"preprocessor_config.json"}


# --- classify -----------------------------------------------------------------


@pytest.mark.parametrize(
    "config, files, kind",
    [
        ({"model_type": "whisper"}, PRE, Kind("speech", whisper=True)),
        ({"model_type": "parakeet_tdt"}, set(), Kind("speech")),
        ({"model_type": "x", "architectures": ["FooForASR"]}, set(), Kind("speech")),
        # Parakeet's NeMo config names its type only in `target`.
        ({"model_type": "nemo", "target": "nemo.collections.asr.models.EncDecRNNTBPEModel"}, set(), Kind("speech")),
        ({"model_type": "voxtral_tts"}, set(), Kind("voice")),
        ({"model_type": "kokoro"}, set(), Kind("voice")),
        ({"model_type": "qwen3"}, set(), Kind("text")),
        ({"model_type": "gemma4", "vision_config": {}}, set(), Kind("text", vision=True)),
    ],
)
def test_kinds(config, files, kind):
    assert classify(config, files, None) == kind


@pytest.mark.parametrize("config", [None, {}, {"architectures": ["Foo"]}, {"model_type": ""}, ["not", "a", "dict"]])
def test_unknown_is_refused(config):
    assert classify(config, set(), None) == Kind(None, refused=UNKNOWN)


def test_old_mlx_whisper_layout_is_refused():
    kind = classify({"model_type": "whisper"}, set(), None)
    assert kind.kind == "speech" and kind.whisper and kind.refused == OLD_WHISPER


def test_vision_in_mlx_lm_layout_is_refused():
    vlm = {"model_type": "qwen4_moe", "vision_config": {}}
    assert classify(vlm, set(), ["model.layers.0.w", "lm_head.w"]).refused == MLX_LM_LAYOUT
    assert classify(vlm, set(), ["language_model.model.layers.0.w", "vision_tower.w"]) == Kind("text", vision=True)
    assert classify(vlm, set(), None) == Kind("text", vision=True)  # no index: loadable
    # A text-only model in that layout is fine.
    assert classify({"model_type": "qwen3"}, set(), ["model.layers.0.w"]) == Kind("text")


# --- inspect_cached -----------------------------------------------------------


def _checkpoint_files(monkeypatch, files: dict):
    """Fake the hub cache: {(repo, filename): json-able}."""
    import huggingface_hub

    def fake(repo, filename, cache_dir=None):
        if (repo, filename) not in files:
            return None
        path = paths.DATA_DIR / f"fake-{repo.replace('/', '-')}-{filename}"
        path.write_text(json.dumps(files[(repo, filename)]))
        return str(path)

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", fake)


def test_inspect_cached(monkeypatch):
    vlm = {"model_type": "qwen4_moe", "vision_config": {}}
    _checkpoint_files(
        monkeypatch,
        {
            ("org/lm-layout", "config.json"): vlm,
            ("org/lm-layout", "model.safetensors.index.json"): {
                "weight_map": {"model.layers.0.w": "a", "lm_head.w": "a"}
            },
            ("org/vlm-layout", "config.json"): vlm,
            ("org/vlm-layout", "model.safetensors.index.json"): {
                "weight_map": {"language_model.model.layers.0.w": "a", "vision_tower.w": "a"}
            },
            ("org/mlx-whisper", "config.json"): {"model_type": "whisper"},
            ("org/hf-whisper", "config.json"): {"model_type": "whisper"},
            ("org/hf-whisper", "preprocessor_config.json"): {},
        },
    )
    assert model_library.inspect_cached("org/lm-layout").refused == MLX_LM_LAYOUT
    assert model_library.inspect_cached("org/vlm-layout") == Kind("text", vision=True)
    assert model_library.inspect_cached("org/mlx-whisper").refused == OLD_WHISPER
    assert model_library.inspect_cached("org/hf-whisper") == Kind("speech", whisper=True)
    assert model_library.inspect_cached("org/uncached") == Kind(None, refused=UNKNOWN)
