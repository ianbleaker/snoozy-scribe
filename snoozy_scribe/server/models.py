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
    return server_config().get("allow_over_memory") is True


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


def is_downloaded(repo: str) -> bool:
    from huggingface_hub import try_to_load_from_cache

    found = try_to_load_from_cache(repo, "config.json", cache_dir=cache_dir()[0])
    return isinstance(found, str)


def downloaded_size(repo: str) -> int:
    """Bytes the repo takes in the cache; 0 if not cached."""
    from huggingface_hub import scan_cache_dir

    directory = cache_dir()[0]
    if not directory.is_dir():
        return 0
    for cached in scan_cache_dir(directory).repos:
        if cached.repo_type == "model" and cached.repo_id == repo:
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
