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


@pytest.fixture
def no_wanted(monkeypatch):
    """No feature wants a model, so entries() lists only the cache and the added repos."""
    monkeypatch.setattr(model_library, "wanted_models", lambda: [])


def test_choices_filter_by_kind(monkeypatch, state, no_wanted):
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


def test_remember_and_forget(monkeypatch, state, no_wanted):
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


# --- add check ------------------------------------------------------------------

from types import SimpleNamespace  # noqa: E402

import huggingface_hub  # noqa: E402
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError  # noqa: E402

from snoozy_scribe.model_library import NEEDS_WHISPER, NETWORK, NOT_MLX  # noqa: E402


def _fake_hub(monkeypatch, repos: dict, downloads: list | None = None):
    """repos: {repo: ({filename: json-able}, tags) or an exception}."""

    class Api:
        def model_info(self, repo, files_metadata=False):
            found = repos[repo]
            if isinstance(found, Exception):
                raise found
            files, tags = found
            siblings = [SimpleNamespace(rfilename=name, size=1000) for name in files]
            return SimpleNamespace(siblings=siblings, tags=tags, library_name=None)

    def download(repo, filename, cache_dir=None):
        if downloads is not None:
            downloads.append((repo, filename, cache_dir))
        path = paths.DATA_DIR / f"hub-{repo.replace('/', '-')}-{filename}"
        path.write_text(json.dumps(repos[repo][0][filename]))
        return str(path)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)


WHISPER = ({"config.json": {"model_type": "whisper"}, "preprocessor_config.json": {}, "w.safetensors": 0}, ["mlx"])
PARAKEET = ({"config.json": {"model_type": "parakeet_tdt"}}, ["mlx"])
CHAT = ({"config.json": {"model_type": "qwen3"}}, ["mlx"])


def test_inspect_remote_uses_a_scratch_cache(monkeypatch, state):
    downloads = []
    vlm = {"model_type": "x", "vision_config": {}}
    _fake_hub(
        monkeypatch,
        {"org/vlm": ({"config.json": vlm, "model.safetensors.index.json": {"weight_map": {"model.a": "f"}}}, [])},
        downloads,
    )
    kind, size, mlx = model_library.inspect_remote("org/vlm")
    assert kind.refused == MLX_LM_LAYOUT and size == 2000 and mlx is False
    from snoozy_scribe import models as local_models

    real = str(local_models.cache_dir()[0])
    assert [f for _r, f, _c in downloads] == ["config.json", "model.safetensors.index.json"]
    assert all(cache and cache != real for _r, _f, cache in downloads)


def test_add_remembers_the_kind(monkeypatch, state):
    _fake_hub(monkeypatch, {"org/whisper": WHISPER})
    entry, message = model_library.add("org/whisper", "speech", whisper=True)
    assert message is None
    assert entry == model_library.Entry("org/whisper", "speech", whisper=True)
    assert load_state()["library"] == [
        {"repo": "org/whisper", "kind": "speech", "whisper": True, "vision": False, "mlx": True}
    ]


def test_add_refuses_the_wrong_kind(monkeypatch, state):
    _fake_hub(monkeypatch, {"org/chat": CHAT, "org/parakeet": PARAKEET})
    assert model_library.add("org/chat", "speech") == (
        None, "This is a Text model; this picker needs a Speech model.",
    )
    assert model_library.add("org/parakeet", "speech", whisper=True) == (None, NEEDS_WHISPER)
    assert "library" not in load_state() or load_state()["library"] == []


def test_add_refuses_what_the_engine_cant_load(monkeypatch, state):
    _fake_hub(
        monkeypatch,
        {"org/old": ({"config.json": {"model_type": "whisper"}}, ["mlx"]), "org/none": ({"README.md": 0}, ["mlx"])},
    )
    assert model_library.add("org/old") == (None, OLD_WHISPER)
    assert model_library.add("org/none") == (None, UNKNOWN)


def test_add_warns_on_non_mlx(monkeypatch, state):
    _fake_hub(monkeypatch, {"org/hf": ({"config.json": {"model_type": "qwen3"}}, ["transformers"])})
    entry, message = model_library.add("org/hf", "text")
    assert entry.mlx is False and message == NOT_MLX
    assert model_library.entries([])[0].mlx is False


@pytest.mark.parametrize(
    "error, message",
    [
        (GatedRepoError.__new__(GatedRepoError), "org/x is gated"),
        (RepositoryNotFoundError.__new__(RepositoryNotFoundError), "Not found: org/x"),
        (ConnectionError("offline"), NETWORK),
    ],
)
def test_add_errors(monkeypatch, state, error, message):
    _fake_hub(monkeypatch, {"org/x": error})
    entry, text = model_library.add("org/x")
    assert entry is None and text.startswith(message)


# --- used_by --------------------------------------------------------------------


def test_used_by(monkeypatch, server):
    monkeypatch.setattr(model_library, "inspect_cached", lambda repo: Kind(None, refused=UNKNOWN))
    server(
        config={"models": {"chat": "org/llm", "stt": "org/whisper", "tts": None}, "endpoints": {"stt": False}},
        dictation={"whisper_model": "org/whisper", "cleanup_model": "org/llm"},
        whisper_model="org/whisper",
        transcript_cleanup={"model": "org/llm"},
    )
    assert model_library.used_by("org/whisper") == ["Dictation", "Transcription"]
    assert model_library.used_by("org/llm") == ["Dictation", "Transcript cleanup", "Sharing"]
    from snoozy_scribe import chat_client

    chat_client.set_default_model("org/llm")
    assert model_library.used_by("org/llm") == ["Dictation", "Transcript cleanup", "Chat", "Sharing"]
    assert model_library.used_by("org/other") == []


def test_entries_use_a_scans_kinds_without_reading_files(monkeypatch, state):
    def boom(repo):
        raise AssertionError("read the cache")

    monkeypatch.setattr(model_library, "inspect_cached", boom)
    kinds = {"org/whisper": Kind("speech", whisper=True), "org/chat": Kind("text")}
    # The features' models resolve from the scan too (#199), so stt's default is listed uncached.
    from snoozy_scribe.server.models import default_model

    assert model_library.choices("speech", "org/default", whisper=True, cached=kinds) == [
        "org/default", "org/whisper", default_model("stt"),
    ]


def test_models_in_use(monkeypatch, server):
    from snoozy_scribe import chat_client

    monkeypatch.setattr(model_library, "inspect_cached", lambda repo: Kind(None, refused=UNKNOWN))
    server(
        config={"models": {"chat": "org/llm", "stt": "org/server-stt", "tts": None}, "endpoints": {"stt": False}},
        dictation={"whisper_model": "org/whisper", "cleanup_model": "org/llm"},
        whisper_model="org/file",
    )
    chat_client.set_default_model("org/chat-window")
    assert model_library.models_in_use() == ["org/llm", "org/whisper", "org/chat-window"]


# --- wanted_models (#199) -------------------------------------------------------


def _no_sharing(monkeypatch):
    from snoozy_scribe.server import models

    monkeypatch.setattr(models, "endpoint_enabled", lambda role: False)


def test_entries_list_every_features_default_uncached(monkeypatch, state):
    from snoozy_scribe import settings_store
    from snoozy_scribe.local_llm import default_cleanup_model
    from snoozy_scribe.server.models import default_model

    _fake_kinds(monkeypatch, {})
    _no_sharing(monkeypatch)
    monkeypatch.setattr(settings_store, "effective_config_or_empty", lambda: {})
    listed = model_library.entries([])
    assert {e.repo for e in listed} == {
        default_model("stt"),
        default_cleanup_model(),
        model_library.chat_default(),
    }
    assert not any(e.cached for e in listed)
    assert len(listed) == len({e.repo for e in listed})
    stt = next(e for e in listed if e.repo == default_model("stt"))
    assert stt.kind == "speech" and stt.whisper


def test_wanted_repo_that_is_stored_is_listed_once(monkeypatch, state):
    from snoozy_scribe import settings_store

    _fake_kinds(monkeypatch, {})
    _no_sharing(monkeypatch)
    config = {"transcript_cleanup": {"model": "org/llm"}}
    monkeypatch.setattr(settings_store, "effective_config_or_empty", lambda: config)
    model_library.remember("org/llm", "text", vision=True)
    entries = [e for e in model_library.entries([]) if e.repo == "org/llm"]
    assert entries == [model_library.Entry("org/llm", "text", vision=True)]


def test_wanted_models_include_enabled_sharing_roles(monkeypatch, state):
    from snoozy_scribe import settings_store
    from snoozy_scribe.server import models

    _fake_kinds(monkeypatch, {})
    monkeypatch.setattr(settings_store, "effective_config_or_empty", lambda: {})
    monkeypatch.setattr(models, "endpoint_enabled", lambda role: role == "tts")
    monkeypatch.setattr(models, "assigned", lambda role: f"org/{role}")
    assert ("org/tts", "voice", False) in model_library.wanted_models()
    assert not any(repo in ("org/chat", "org/stt") for repo, _, _ in model_library.wanted_models())


# --- migrate_legacy_whisper (#199) -----------------------------------------------

LEGACY = "mlx-community/whisper-large-v3-turbo"
TWIN = "mlx-community/whisper-large-v3-turbo-asr-fp16"


@pytest.fixture
def config_file():
    """Write config.yaml; restored after."""
    import yaml

    path = paths.DEFAULT_CONFIG_PATH
    saved = path.read_text() if path.exists() else None

    def write(data: dict) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = yaml.safe_dump(data)
        path.write_text(text)
        return text

    yield write
    if saved is None:
        path.unlink(missing_ok=True)
    else:
        path.write_text(saved)


def _not_cached(monkeypatch):
    from snoozy_scribe.server import models

    monkeypatch.setattr(models, "_is_cached", lambda repo, filename: False)


def test_legacy_whisper_becomes_its_twin_in_config(monkeypatch, state, config_file):
    from snoozy_scribe import settings_store

    _not_cached(monkeypatch)
    config_file({"whisper_model": LEGACY, "dictation": {"whisper_model": LEGACY}})
    state({"library": [{"repo": LEGACY, "kind": "speech", "whisper": True}]})
    model_library.migrate_legacy_whisper()
    assert settings_store.read_store() == {"whisper_model": TWIN, "dictation": {"whisper_model": TWIN}}
    assert load_state()["library"] == []
    assert load_state()["legacy_whisper_migrated"] is True


def test_legacy_whisper_migration_runs_once(monkeypatch, state, config_file):
    _not_cached(monkeypatch)
    config_file({"whisper_model": LEGACY})
    model_library.migrate_legacy_whisper()
    first = STATE_PATH.read_text()
    model_library.migrate_legacy_whisper()
    assert STATE_PATH.read_text() == first


def test_legacy_whisper_other_repo_is_left_alone(monkeypatch, state, config_file):
    _not_cached(monkeypatch)
    text = config_file({"whisper_model": "org/other-whisper"})
    model_library.migrate_legacy_whisper()
    assert paths.DEFAULT_CONFIG_PATH.read_text() == text


def test_legacy_whisper_uncached_gives_the_default(monkeypatch):
    from snoozy_scribe.models import transcription_model
    from snoozy_scribe.server.models import default_model

    _not_cached(monkeypatch)
    monkeypatch.setattr(model_library, "inspect_cached", lambda repo: Kind(None, refused=UNKNOWN))
    assert transcription_model({"whisper_model": LEGACY}) == default_model("stt")


def test_scan_kinds_answers_kind_of_without_reading(monkeypatch):
    def fail(repo):
        raise AssertionError(f"read {repo}")

    monkeypatch.setattr(model_library, "inspect_cached", fail)
    with model_library.scan_kinds({"org/lm": Kind("text")}):
        assert model_library.kind_of("org/lm") == Kind("text")
    read = []
    monkeypatch.setattr(model_library, "inspect_cached", lambda repo: read.append(repo) or Kind("text"))
    assert model_library.kind_of("org/lm") == Kind("text")
    assert read == ["org/lm"]


def test_rescan_resolves_watchers_from_the_last_scan(monkeypatch):
    import threading

    from snoozy_scribe.settings_sections.model_picker import ModelStatus

    class Downloader:
        def add_listener(self, fn):
            pass

    def fail(repo):
        raise AssertionError(f"read {repo}")

    status = ModelStatus(Downloader())
    status.scan = {"kinds": {"org/lm": Kind("text")}}
    seen = []
    status.watch(lambda: [seen.append(model_library.kind_of("org/lm")) or "org/lm"])
    monkeypatch.setattr(model_library, "inspect_cached", fail)
    monkeypatch.setattr(threading.Thread, "start", lambda self: None)
    status.rescan()
    assert seen == [Kind("text")]


# --- catalog picks ------------------------------------------------------------

QWEN3 = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
E4B = "mlx-community/gemma-4-e4b-it-4bit"


def test_remember_pick_stores_the_catalogs_kind(state):
    model_library.remember_pick(E4B)
    model_library.remember_pick(E4B)
    stored = [item for item in model_library._stored() if item["repo"] == E4B]
    assert len(stored) == 1
    assert stored[0]["kind"] == "text" and stored[0]["vision"] is True


def test_remember_pick_keeps_an_existing_entry(state):
    model_library.remember(QWEN3, "text", mlx=False)
    model_library.remember_pick(QWEN3)
    assert [item["mlx"] for item in model_library._stored() if item["repo"] == QWEN3] == [False]


def test_remember_pick_refuses_an_unknown_repo(state):
    with pytest.raises(ValueError):
        model_library.remember_pick("org/unknown")


def test_recommended_entries_skip_listed_repos(monkeypatch, state):
    from snoozy_scribe import settings_store, sysutil

    _fake_kinds(monkeypatch, {E4B: Kind("text", vision=True)})
    _no_sharing(monkeypatch)
    monkeypatch.setattr(sysutil, "ram_bytes", lambda: 64 * 1024**3)
    monkeypatch.setattr(settings_store, "effective_config_or_empty", lambda: {})
    listed = model_library.recommended_entries([E4B])
    repos = [e.repo for e in listed]
    # e4b is cached; the Unbound model is the chat default (wanted); Qwen3-4B
    # is neither, so it's recommended.
    assert repos == [QWEN3, "mlx-community/gemma-4-26b-a4b-it-4bit"]
    assert all(e.kind == "text" and not e.cached for e in listed)
    assert not listed[0].vision


def test_a_wanted_catalog_pick_keeps_its_vision(monkeypatch, state):
    from snoozy_scribe import settings_store, sysutil

    _fake_kinds(monkeypatch, {})
    _no_sharing(monkeypatch)
    monkeypatch.setattr(sysutil, "ram_bytes", lambda: 64 * 1024**3)
    monkeypatch.setattr(settings_store, "effective_config_or_empty", lambda: {})
    listed = {e.repo: e for e in model_library.entries([])}
    assert listed["nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit"].vision
    assert not any(e.vision for e in listed.values() if e.kind == "speech")
