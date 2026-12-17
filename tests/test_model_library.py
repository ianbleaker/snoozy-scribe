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


# --- library storage ----------------------------------------------------------

from snoozy_scribe.dictation.state import STATE_PATH, load_state  # noqa: E402


@pytest.fixture
def state():
    """Write data/dictation-state.json; restored after."""
    saved = STATE_PATH.read_text() if STATE_PATH.exists() else None

    def write(data: dict):
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATE_PATH.write_text(json.dumps(data))

    write({})
    yield write
    if saved is None:
        STATE_PATH.unlink(missing_ok=True)
    else:
        STATE_PATH.write_text(saved)


def _fake_kinds(monkeypatch, kinds: dict):
    monkeypatch.setattr(model_library, "inspect_cached", lambda repo: kinds.get(repo, Kind(None, refused=UNKNOWN)))


def test_choices_filter_by_kind(monkeypatch, state):
    _fake_kinds(
        monkeypatch,
        {
            "org/whisper": Kind("speech", whisper=True),
            "org/parakeet": Kind("speech"),
            "org/old-whisper": Kind("speech", whisper=True, refused=OLD_WHISPER),
            "org/chat": Kind("text"),
            "org/weird": Kind(None, refused=UNKNOWN),
        },
    )
    model_library.remember("org/added-voice", "voice")
    model_library.remember("org/added-whisper", "speech", whisper=True)
    cached = ["org/whisper", "org/parakeet", "org/old-whisper", "org/chat", "org/weird"]
    assert model_library.choices("speech", "org/default", cached=cached) == [
        "org/default", "org/whisper", "org/parakeet", "org/added-whisper",
    ]
    assert model_library.choices("speech", "org/whisper", whisper=True, cached=cached) == [
        "org/whisper", "org/added-whisper",
    ]
    assert model_library.choices("text", "org/default", cached=cached) == ["org/default", "org/chat"]
    assert model_library.choices("voice", "org/default", cached=cached) == ["org/default", "org/added-voice"]
    other = [e for e in model_library.entries(cached) if e.repo == "org/weird"]
    assert other[0].kind is None and other[0].cached


def test_remember_and_forget(monkeypatch, state):
    _fake_kinds(monkeypatch, {})
    model_library.remember("org/a", "text", vision=True, mlx=False)
    model_library.remember("org/a", "text", vision=True, mlx=False)
    [entry] = model_library.entries([])
    assert entry == model_library.Entry("org/a", "text", vision=True, mlx=False)
    model_library.forget("org/a")
    assert model_library.entries([]) == []


def test_migration_moves_added_repos(monkeypatch, state):
    _fake_kinds(monkeypatch, {"org/whisper": Kind("speech", whisper=True), "org/vlm": Kind("text", vision=True)})
    state(
        {
            "server": {
                "port": 1234,
                "added": {"stt": ["org/whisper", "org/uncached-stt"], "chat": ["org/vlm"], "tts": ["org/voice"]},
            }
        }
    )
    model_library.migrate()
    saved = load_state()
    assert saved["library_migrated"] is True
    assert saved["server"] == {"port": 1234}
    assert saved["library"] == [
        {"repo": "org/whisper", "kind": "speech", "whisper": True, "vision": False, "mlx": True},
        {"repo": "org/uncached-stt", "kind": "speech", "whisper": False, "vision": False, "mlx": True},
        {"repo": "org/vlm", "kind": "text", "whisper": False, "vision": True, "mlx": True},
        {"repo": "org/voice", "kind": "voice", "whisper": False, "vision": False, "mlx": True},
    ]


def test_migration_runs_once(monkeypatch, state):
    _fake_kinds(monkeypatch, {})
    state({"server": {"added": {"chat": ["org/a"]}}})
    model_library.migrate()
    first = STATE_PATH.read_text()
    model_library.migrate()
    assert STATE_PATH.read_text() == first
    # Even if an older version writes server.added again.
    state({**json.loads(first), "server": {"added": {"chat": ["org/b"]}}})
    model_library.migrate()
    assert [item["repo"] for item in load_state()["library"]] == ["org/a"]


def test_migration_with_no_state(monkeypatch, state):
    _fake_kinds(monkeypatch, {})
    model_library.migrate()
    assert load_state() == {"library": [], "library_migrated": True}
