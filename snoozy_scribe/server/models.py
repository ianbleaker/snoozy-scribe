"""Which model serves each role, where the models live, and whether they fit.

Clients name a role (`chat`, `stt`, `tts`) instead of a model; `assigned()`
maps it to a Hugging Face repo. Engine models live in the Hugging Face hub
cache shared with other MLX tools, not in data/models (dictation's own
folder). Nothing here downloads: a role whose model isn't cached is reported
as such and the gateway refuses it.

Config is read on every call, so edits to config.yaml's `server:` section
apply without a restart.
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
from pathlib import Path

from snoozy_scribe import paths
from snoozy_scribe.config import load_config
from snoozy_scribe.dictation.state import load_state

log = logging.getLogger(__name__)

ROLES = ("chat", "stt", "tts")

DEFAULT_PORT = 52710
DEFAULT_IDLE_MINUTES = 10
# Refuse to start the engine when the assigned models add up to more than
# this share of RAM, unless server.allow_over_memory is true.
MEMORY_LIMIT = 0.75
# The larger chat default needs a Mac with at least this much RAM.
LARGE_CHAT_RAM = 32 * 1024**3

# Voxtral's presets, from mlx_audio/tts/models/voxtral_tts/README.md.
# mlx_vlm.server has no voices endpoint, so the gateway serves this table.
KNOWN_VOICES: dict[str, dict[str, list[str]]] = {
    "mlx-community/Voxtral-4B-TTS-2603-mlx-4bit": {
        "en": ["casual_male", "casual_female", "cheerful_female", "neutral_male", "neutral_female"],
        "fr": ["fr_male", "fr_female"],
        "es": ["es_male", "es_female"],
        "de": ["de_male", "de_female"],
        "it": ["it_male", "it_female"],
        "pt": ["pt_male", "pt_female"],
        "nl": ["nl_male", "nl_female"],
        "ar": ["ar_male"],
        "hi": ["hi_male", "hi_female"],
    },
}


def server_config() -> dict:
    """config.yaml's `server:` section, or {} if missing or unreadable.

    load_config exits on a bad file; that must not take down a request
    handler or timer thread, so it is logged and treated as empty.
    """
    try:
        config = load_config(paths.DEFAULT_CONFIG_PATH)
    except SystemExit as e:
        log.warning("model server: ignoring config: %s", e)
        return {}
    section = config.get("server")
    return section if isinstance(section, dict) else {}


def server_state() -> dict:
    """The `server` dict in data/dictation-state.json (menu and Settings choices)."""
    section = load_state().get("server")
    return section if isinstance(section, dict) else {}


def enabled() -> bool:
    """Whether the gateway should run: menu choice > config.yaml > off."""
    state = server_state()
    if "enabled" in state:
        return bool(state["enabled"])
    return bool(server_config().get("enabled", False))


def port() -> int:
    try:
        return int(server_config().get("port", DEFAULT_PORT))
    except (TypeError, ValueError):
        return DEFAULT_PORT


def idle_minutes() -> float:
    """Idle time before the engine stops. SNOOZY_SERVER_IDLE_MINUTES overrides config (testing)."""
    for value in (os.environ.get("SNOOZY_SERVER_IDLE_MINUTES"), server_config().get("idle_minutes")):
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            log.warning("model server: ignoring idle_minutes %r", value)
    return DEFAULT_IDLE_MINUTES


def allow_over_memory() -> bool:
    """Whether to load models over MEMORY_LIMIT: Settings choice > config.yaml > no."""
    state = server_state()
    if "allow_over_memory" in state:
        return bool(state["allow_over_memory"])
    return server_config().get("allow_over_memory") is True


def added(role: str) -> list[str]:
    """Repo ids the user added to `role`'s choices with "Other repo id…"."""
    section = server_state().get("added")
    repos = section.get(role) if isinstance(section, dict) else None
    return [r for r in repos if isinstance(r, str) and r] if isinstance(repos, list) else []


def guess_role(repo: str) -> str | None:
    """The role a cached repo probably serves, from its cached config.json.

    Lowercase substring match on model_type and architectures (and NeMo's
    `target`, the only type field Parakeet's config has): whisper,
    parakeet or asr is stt; tts, voxtral_tts or kokoro is tts; any other
    config with a model_type is chat. No cached config: None.
    """
    import json

    from huggingface_hub import try_to_load_from_cache

    found = try_to_load_from_cache(repo, "config.json", cache_dir=cache_dir()[0])
    if not isinstance(found, str):
        return None
    try:
        config = json.loads(Path(found).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    model_type = config.get("model_type")
    architectures = config.get("architectures")
    names = [str(model_type or ""), str(config.get("target") or "")]
    if isinstance(architectures, list):
        names += [str(a) for a in architectures]
    text = " ".join(names).lower()
    if any(word in text for word in ("whisper", "parakeet", "asr")):
        return "stt"
    if any(word in text for word in ("tts", "voxtral_tts", "kokoro")):
        return "tts"
    return "chat" if model_type else None


def role_choices(role: str, cached_repos) -> list[str]:
    """`role`'s popup entries, before None and Other: the default, cached
    repos guessed to serve it, then the user's added ids. No duplicates."""
    choices = [default_model(role)]
    choices += [repo for repo in cached_repos if guess_role(repo) == role]
    choices += added(role)
    return list(dict.fromkeys(choices))


def ram_bytes() -> int:
    return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True).stdout)


def default_model(role: str) -> str:
    if role == "chat":
        if ram_bytes() >= LARGE_CHAT_RAM:
            return "mlx-community/gemma-4-26b-a4b-it-4bit"
        return "mlx-community/gemma-4-12B-it-4bit"
    if role == "stt":
        # Not the mlx-whisper layout `whisper-large-v3-turbo` that dictation
        # uses: mlx_vlm.server can't load that one.
        return "mlx-community/whisper-large-v3-turbo-asr-fp16"
    if role == "tts":
        return "mlx-community/Voxtral-4B-TTS-2603-mlx-4bit"
    raise ValueError(f"unknown role {role!r}")


def assigned(role: str) -> str | None:
    """The model serving `role`: state override > config.yaml > default.

    A stored null in the state file means the user chose None.
    """
    state_models = server_state().get("models")
    if isinstance(state_models, dict) and role in state_models:
        return state_models[role] or None
    config_models = server_config().get("models")
    if isinstance(config_models, dict) and config_models.get(role):
        return str(config_models[role])
    return default_model(role)


def cache_dir() -> tuple[Path, str]:
    """The hub cache engine models load from, and where that choice came from."""
    configured = server_config().get("model_cache_dir")
    if configured:
        return paths.resolve(configured), "server.model_cache_dir"
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser(), "HF_HUB_CACHE"
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub", "HF_HOME"
    return Path.home() / ".cache/huggingface/hub", "default"


# Repos the app is downloading right now (Settings › Models).
_downloading: set[str] = set()
_downloading_lock = threading.Lock()


def mark_downloading(repo: str) -> None:
    with _downloading_lock:
        _downloading.add(repo)


def unmark_downloading(repo: str) -> None:
    with _downloading_lock:
        _downloading.discard(repo)


def is_downloading(repo: str) -> bool:
    with _downloading_lock:
        return repo in _downloading


def repo_folder(repo: str) -> Path:
    """The repo's folder in the hub cache (it may not exist)."""
    return cache_dir()[0] / ("models--" + repo.replace("/", "--"))


def is_downloaded(repo: str) -> bool:
    """Whether the repo is fully in the cache.

    config.json lands early, so a download in progress, or a cancelled one
    (its blobs/<hash>.<random>.incomplete files are left to resume from),
    doesn't count. A resumed download can leave an empty .incomplete beside
    its finished blob, so only one whose blob is missing counts.
    """
    from huggingface_hub import try_to_load_from_cache

    if is_downloading(repo):
        return False
    found = try_to_load_from_cache(repo, "config.json", cache_dir=cache_dir()[0])
    if not isinstance(found, str):
        return False
    blobs = repo_folder(repo) / "blobs"
    return not any(not (blobs / part.name.split(".")[0]).exists() for part in blobs.glob("*.incomplete"))


# Remote sizes by repo, for this session; only successes are kept.
_remote_sizes: dict[str, int] = {}


def remote_size(repo: str) -> int | None:
    """The repo's total size on the Hub, or None on any error (offline, not
    found). Asks the network: never call it on the main thread."""
    if repo in _remote_sizes:
        return _remote_sizes[repo]
    from huggingface_hub import snapshot_download

    try:
        files = snapshot_download(repo, cache_dir=cache_dir()[0], dry_run=True)
        size = sum(f.file_size or 0 for f in files)
    except Exception as e:
        log.info("model server: no remote size for %s: %s", repo, e)
        return None
    _remote_sizes[repo] = size
    return size


def cached_repos() -> list:
    """Every model repo in the hub cache (huggingface_hub CachedRepoInfo)."""
    from huggingface_hub import scan_cache_dir

    directory = cache_dir()[0]
    if not directory.is_dir():
        return []
    return sorted(
        (repo for repo in scan_cache_dir(directory).repos if repo.repo_type == "model"),
        key=lambda repo: repo.repo_id.lower(),
    )


def delete_repo(repo: str) -> None:
    """Remove every cached revision of `repo`, and any partial download."""
    import shutil

    from huggingface_hub import scan_cache_dir

    directory = cache_dir()[0]
    if directory.is_dir():
        info = scan_cache_dir(directory)
        hashes = [
            revision.commit_hash
            for cached in info.repos
            if cached.repo_type == "model" and cached.repo_id == repo
            for revision in cached.revisions
        ]
        if hashes:
            info.delete_revisions(*hashes).execute()
    # Blobs of a cancelled download belong to no revision.
    shutil.rmtree(repo_folder(repo), ignore_errors=True)


def downloaded_size(repo: str) -> int:
    """Bytes the repo takes in the cache; 0 if not cached."""
    for cached in cached_repos():
        if cached.repo_id == repo:
            return cached.size_on_disk
    return 0


def memory_check(repos) -> tuple[int, int, bool]:
    """(cached bytes of `repos`, RAM bytes, whether they exceed MEMORY_LIMIT of RAM)."""
    total = sum(downloaded_size(repo) for repo in dict.fromkeys(r for r in repos if r))
    ram = ram_bytes()
    return total, ram, total > ram * MEMORY_LIMIT


def voices(tts_repo: str | None, lang: str | None = None) -> list[str]:
    """Known voices for `tts_repo`, for one language or all of them."""
    table = KNOWN_VOICES.get(tts_repo or "", {})
    if lang:
        return list(table.get(lang.lower().split("-")[0], []))
    return [voice for group in table.values() for voice in group]
