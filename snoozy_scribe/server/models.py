"""Which model serves each role, where the models live, and whether they fit.

Clients name a role (`chat`, `stt`, `tts`) instead of a model; `assigned()`
maps it to a Hugging Face repo. Engine models live in the Hugging Face hub
cache shared with other MLX tools (snoozy_scribe.models.cache_dir), like
every other model the app uses. Nothing here downloads: a role whose model isn't cached is reported
as such and the gateway refuses it.

Choices live in config.yaml's `server:` section, written by the menu and
Settings (`update_server`) or by hand; the LAN API key alone stays in
data/dictation-state.json. Config is read on every call, so edits apply
without a restart.
"""

from __future__ import annotations

import functools
import logging
import os
import secrets
import threading
from collections.abc import Callable
from pathlib import Path

from snoozy_scribe import settings_store
from snoozy_scribe.config import ConfigError
from snoozy_scribe.dictation.state import load_state, update_state
from snoozy_scribe.models import cache_complete, cache_dir, repo_folder  # noqa: F401 (re-exported)
from snoozy_scribe.sysutil import ram_bytes  # noqa: F401 (re-exported)

log = logging.getLogger(__name__)

ROLES = ("chat", "stt", "tts")

DEFAULT_PORT = 52710
DEFAULT_IDLE_MINUTES = 10
# The engines' memory limit as a share of RAM (pool admission, #165),
# unless server.allow_over_memory is true.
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

    A bad file must not take down a request handler or timer thread, so it
    is logged and treated as empty.
    """
    section = settings_store.effective_config_or_empty().get("server")
    return section if isinstance(section, dict) else {}


_MISSING = object()


def _lookup(section: dict, path: tuple[str, ...]):
    node = section
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return _MISSING
        node = node[key]
    return node


def server_choice(key: str | tuple[str, ...], coerce: Callable, default, config_coerce: Callable | None = None):
    """A server choice: config.yaml `server:` > default.

    `key` is a key or a path into nested dicts (`("endpoints", "chat")`).
    The found value is converted by `config_coerce` when given (a stricter
    check for security settings, which Settings' own writes pass), else by
    `coerce`.
    """
    path = (key,) if isinstance(key, str) else key
    value = _lookup(server_config(), path)
    if value is not _MISSING:
        return (config_coerce or coerce)(value)
    return default


def update_server(change: Callable[[dict], None]) -> None:
    """Apply `change(server_section)` to config.yaml's `server:` section
    (settings_store.update). A config.yaml that isn't valid YAML is left
    alone: the change is logged and dropped."""

    def apply(config: dict) -> None:
        section = config.get("server")
        if not isinstance(section, dict):
            section = {}
            config["server"] = section
        change(section)

    try:
        settings_store.update(apply)
    except ConfigError as e:
        log.warning("model server: couldn't save a choice: %s", e)


def _is_true(value) -> bool:
    # config.yaml security switches count only as a real `true`, so a
    # stray `lan_access: "yes"` stays off.
    return value is True


def enabled() -> bool:
    """Whether the gateway should run: config.yaml > off."""
    return server_choice("enabled", bool, False)


def port() -> int:
    """The gateway's port: config.yaml > DEFAULT_PORT."""
    try:
        return int(server_choice("port", int, DEFAULT_PORT))
    except (TypeError, ValueError):
        return DEFAULT_PORT


def _origins(value, source: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(origin, str) for origin in value):
        log.warning("model server: ignoring allowed_origins in %s: it must be a list of origins", source)
        return []
    return [origin.removesuffix("/") for origin in value]


def allowed_origins() -> list[str]:
    """`allowed_origins` (config.yaml, else none): exact browser
    origins (`http://localhost:3000`) the gateway accepts outside `/scribe/v1`.
    Anything but a list of strings is ignored with a warning. One trailing `/`
    is dropped from each entry."""
    return server_choice(
        "allowed_origins",
        lambda value: _origins(value, "Settings"),
        [],
        config_coerce=lambda value: _origins(value, "config.yaml"),
    )


def lan_port() -> int:
    """The HTTPS port other devices use with LAN access on (#133): `lan_port`
    (config.yaml), else the port after `port`."""
    try:
        return int(server_choice("lan_port", int, port() + 1))
    except (TypeError, ValueError):
        return port() + 1


def idle_minutes() -> float:
    """Idle time before the engine stops: config.yaml > DEFAULT_IDLE_MINUTES.
    SNOOZY_SERVER_IDLE_MINUTES overrides both (testing)."""
    value = os.environ.get("SNOOZY_SERVER_IDLE_MINUTES")
    if value is not None:
        try:
            return float(value)
        except ValueError:
            log.warning("model server: ignoring idle_minutes %r", value)
    try:
        return float(server_choice("idle_minutes", float, DEFAULT_IDLE_MINUTES))
    except (TypeError, ValueError):
        log.warning("model server: ignoring an invalid idle_minutes")
        return DEFAULT_IDLE_MINUTES


NEVER = "never"
# Never idles out, loads when the server starts and is never evicted (#165).
PINNED = "pinned"


IDLE_KEY = "model_idle"
IDLE_MIGRATED_KEY = "model_idle_migrated"


def idle_value(value) -> float | str | None:
    """A per-model unload setting: positive minutes, NEVER or PINNED; None
    for anything else."""
    if value in (NEVER, PINNED):
        return value
    if not isinstance(value, bool) and isinstance(value, (int, float)) and 0 < value < float("inf"):
        return value
    return None


def model_idle(repo: str) -> float | str | None:
    """`repo`'s own unload setting (#219): minutes, NEVER (not unloaded when
    idle, not started early), PINNED (started at once and kept loaded while
    something uses it), or None for the default (idle_minutes())."""
    saved = server_config().get(IDLE_KEY)
    return idle_value(saved.get(repo)) if isinstance(saved, dict) else None


def set_model_idle(repo: str, value: float | str | None) -> None:
    """Save `repo`'s unload setting; None removes it (use the default)."""
    if value is not None and idle_value(value) is None:
        raise ValueError(f"invalid unload setting for {repo}: {value!r}")

    def change(saved: dict) -> None:
        settings = saved.get(IDLE_KEY)
        settings = settings if isinstance(settings, dict) else {}
        if value is None:
            settings.pop(repo, None)
        else:
            settings[repo] = value
        if settings:
            saved[IDLE_KEY] = settings
        else:
            saved.pop(IDLE_KEY, None)

    update_server(change)


def model_idle_timeout(repo: str) -> float | None:
    """Seconds `repo` may sit idle before it unloads; None = never."""
    value = model_idle(repo)
    if value in (NEVER, PINNED):
        return None
    if value is None:
        return idle_minutes() * 60
    return float(value) * 60


def roles_using(repo: str) -> list[str]:
    """The enabled server roles assigned `repo`."""
    return [role for role in ROLES if endpoint_enabled(role) and assigned(role) == repo]


def _stronger(a: float | str | None, b: float | str | None) -> float | str | None:
    """The stronger of two unload settings: PINNED > NEVER > more minutes."""
    rank = {PINNED: 2, NEVER: 1}
    if a is None or b is None:
        return b if a is None else a
    if rank.get(a, 0) != rank.get(b, 0):
        return a if rank.get(a, 0) > rank.get(b, 0) else b
    return a if a in rank else max(a, b)


# Old per-use unload settings, gone since #219 (read only by the migration).
OLD_DICTATION_IDLE = 15  # config.py's old default for both dictation keys
OLD_IDLE_KEYS = (("server", "role_idle_minutes"), ("dictation", "idle_minutes"), ("dictation", "cleanup_idle_minutes"))


def _old_dictation_idle(value) -> float | str:
    """An old dictation idle value as a per-model one: a Scribe "never" was a
    pin (#196), so it's PINNED; junk was the old default."""
    if value == NEVER:
        return PINNED
    return idle_value(value) if idle_value(value) not in (None, PINNED) else OLD_DICTATION_IDLE


def migrate_model_idle() -> None:
    """Once: turn the per-use unload settings into per-model ones (#219). For
    each model, every value that applied to it keeps the strongest: a role's
    role_idle_minutes (a role with none adds nothing), dictation.idle_minutes
    for dictation's speech model and dictation.cleanup_idle_minutes for its
    cleanup model (else the old default of 15), all read from config.yaml.
    Then the old values are removed."""
    from snoozy_scribe.local_llm import DEFAULT_DICTATION_CLEANUP_MODEL
    from snoozy_scribe.models import dictation_models

    if load_state().get(IDLE_MIGRATED_KEY) is True:
        return
    found: dict[str, float | str] = {}

    def offer(repo, value) -> None:
        if repo and value is not None:
            found[repo] = _stronger(found.get(repo), value)

    config_roles = server_config().get("role_idle_minutes")
    for role in ROLES:
        value = idle_value(config_roles[role]) if isinstance(config_roles, dict) and role in config_roles else None
        offer(assigned(role), value)

    config = settings_store.effective_config_or_empty()
    dictation = config.get("dictation") if isinstance(config.get("dictation"), dict) else {}
    with_cleanup = {**config, "dictation": {**dictation, "cleanup": True}}
    speech, cleanup = dictation_models(with_cleanup)
    offer(speech, _old_dictation_idle(dictation.get("idle_minutes", OLD_DICTATION_IDLE)))
    offer(cleanup or DEFAULT_DICTATION_CLEANUP_MODEL, _old_dictation_idle(dictation.get("cleanup_idle_minutes", OLD_DICTATION_IDLE)))

    def change(saved: dict) -> None:
        settings = saved.get(IDLE_KEY) if isinstance(saved.get(IDLE_KEY), dict) else {}
        for repo, value in found.items():
            settings[repo] = _stronger(idle_value(settings.get(repo)), value)
        if settings:
            saved[IDLE_KEY] = settings
        saved.pop("role_idle_minutes", None)

    update_server(change)
    settings_store.set_override("idle_minutes", None, "dictation")
    settings_store.set_override("cleanup_idle_minutes", None, "dictation")
    update_state(**{IDLE_MIGRATED_KEY: True})
    log.info("model server: per-model unload settings migrated: %s", found)


def warn_ignored_idle_keys() -> None:
    """One log warning per old unload key still in config.yaml (#219)."""
    config = settings_store.effective_config_or_empty()
    for section, key in OLD_IDLE_KEYS:
        values = config.get(section)
        if isinstance(values, dict) and key in values:
            log.warning(
                "config.yaml %s.%s is ignored: models unload per model now, set in Settings › Models", section, key
            )


def allow_over_memory() -> bool:
    """Whether to load models over MEMORY_LIMIT: config.yaml > no."""
    return server_choice("allow_over_memory", bool, False, config_coerce=_is_true)


# Endpoints Settings › Sharing can turn off, with their labels.
ENDPOINTS = {
    "chat": "Chat",
    "stt": "Speech to text",
    "tts": "Text to speech",
    "scribe_dictation": "Scribe dictation",
    "scribe_transcription": "Scribe audio file transcription",
}


def endpoint_enabled(name: str) -> bool:
    """Whether an endpoint answers: config.yaml > on."""
    return server_choice(("endpoints", name), bool, True)


def set_endpoint_enabled(name: str, on: bool) -> None:
    def change(saved: dict) -> None:
        endpoints = saved.get("endpoints") if isinstance(saved.get("endpoints"), dict) else {}
        endpoints[name] = on
        saved["endpoints"] = endpoints

    update_server(change)


def endpoint_disabled_message(name: str) -> str:
    return f"The {ENDPOINTS[name]} endpoint is turned off in Settings › Sharing."


def lan_access() -> bool:
    """Whether other devices may reach the gateway: config.yaml > no."""
    return server_choice("lan_access", bool, False, config_coerce=_is_true)


def api_key() -> str | None:
    """The LAN API key, or None before the first LAN start. Kept in
    data/dictation-state.json (0600), never in config.yaml."""
    saved = load_state().get("server")
    key = saved.get("api_key") if isinstance(saved, dict) else None
    return key if isinstance(key, str) and key else None


def ensure_api_key() -> str:
    """The API key, generated and saved the first time it's needed."""
    key = api_key()
    if key is None:
        key = regenerate_api_key()
    return key


def regenerate_api_key() -> str:
    key = secrets.token_urlsafe(32)
    saved = load_state().get("server")
    update_state(server={**(saved if isinstance(saved, dict) else {}), "api_key": key})
    return key


def _cached_json(repo: str, filename: str):
    """A cached repo file's JSON, or None (not cached, unreadable)."""
    import json

    from huggingface_hub import try_to_load_from_cache

    try:
        found = try_to_load_from_cache(repo, filename, cache_dir=cache_dir()[0])
        return json.loads(Path(found).read_text()) if isinstance(found, str) else None
    except Exception:
        return None


def _is_cached(repo: str, filename: str) -> bool:
    """Whether a repo file is in the local cache."""
    from huggingface_hub import try_to_load_from_cache

    try:
        return isinstance(try_to_load_from_cache(repo, filename, cache_dir=cache_dir()[0]), str)
    except Exception:
        return False


def default_model(role: str) -> str:
    if role == "chat":
        if ram_bytes() >= LARGE_CHAT_RAM:
            return "mlx-community/gemma-4-26b-a4b-it-4bit"
        return "mlx-community/gemma-4-12B-it-4bit"
    if role == "stt":
        # The HF-layout twin of `whisper-large-v3-turbo`, whose older MLX
        # Whisper layout mlx-audio (and so mlx_vlm.server) can't load.
        return "mlx-community/whisper-large-v3-turbo-asr-fp16"
    if role == "tts":
        return "mlx-community/Voxtral-4B-TTS-2603-mlx-4bit"
    raise ValueError(f"unknown role {role!r}")


def assigned(role: str) -> str | None:
    """The model serving `role`: config.yaml's `server.models.<role>`, else
    the default. A present null means the user chose None."""
    config_models = server_config().get("models")
    if isinstance(config_models, dict) and role in config_models:
        return str(config_models[role]) if config_models[role] else None
    return default_model(role)


# Sampling defaults (#172): what the gateway fills in when a chat request
# sends none of these. Each field's valid range, and whether it's an integer.
SAMPLING_FIELDS: dict[str, tuple[float, float, bool]] = {
    "temperature": (0.0, 2.0, False),
    "top_p": (0.0, 1.0, False),
    "top_k": (0, 1000, True),
}


def _sampling_value(field: str, value) -> float | int | None:
    """`value` as a valid `field` value, or None. Bools and non-numbers are
    rejected; top_p must be above 0, the others may be 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    low, high, integer = SAMPLING_FIELDS[field]
    if integer:
        if value != int(value):
            return None
        value = int(value)
    else:
        value = float(value)
    if not low <= value <= high or (field == "top_p" and value == 0):
        return None
    return value


@functools.lru_cache(maxsize=64)
def checkpoint_sampling(repo: str) -> dict:
    """The sampling the checkpoint's generation_config.json recommends:
    whichever of SAMPLING_FIELDS it sets to a valid number. A Hub repo is read
    from the cache only (never downloaded), a local path from its folder.
    Missing, unreadable or non-object files, and `"do_sample": false` (the
    authors asked for greedy), give {}. Memoized per repo."""
    import json

    try:
        local = Path(repo).expanduser()
        if local.is_dir():
            found = local / "generation_config.json"
            if not found.is_file():
                return {}
        else:
            from huggingface_hub import try_to_load_from_cache

            cached = try_to_load_from_cache(repo, "generation_config.json", cache_dir=cache_dir()[0])
            if not isinstance(cached, str):
                return {}
            found = Path(cached)
        config = json.loads(found.read_text())
    except Exception as e:  # any odd repo string or file must not fail a request
        log.info("model server: no sampling defaults for %s: %s", repo, e)
        return {}
    if not isinstance(config, dict) or config.get("do_sample") is False:
        return {}
    sampling = {}
    for field in SAMPLING_FIELDS:
        value = _sampling_value(field, config.get(field))
        if value is not None:
            sampling[field] = value
    return sampling


def _overrides(value, repo: str, source: str) -> dict:
    if not isinstance(value, dict):
        log.warning("model server: ignoring sampling_overrides for %s in %s: not a mapping", repo, source)
        return {}
    valid = {}
    for field, raw in value.items():
        checked = _sampling_value(field, raw) if field in SAMPLING_FIELDS else None
        if checked is None:
            log.warning("model server: ignoring sampling override %s=%r for %s in %s", field, raw, repo, source)
        else:
            valid[field] = checked
    return valid


def sampling_overrides(repo: str) -> dict:
    """The user's sampling overrides for `repo` (config.yaml
    `server.sampling_overrides`, per repo). Invalid fields are logged and
    dropped."""
    return server_choice(("sampling_overrides", repo), lambda value: _overrides(value, repo, "config.yaml"), {})


def set_sampling_override(repo: str, field: str, value: float | int | None) -> None:
    """Set (or with None, clear) one sampling override for `repo`. Clearing
    the last one removes the repo's entry. Invalid fields already there are
    dropped."""
    if field not in SAMPLING_FIELDS:
        raise ValueError(f"unknown sampling field {field!r}")
    if value is not None and _sampling_value(field, value) is None:
        raise ValueError(f"invalid {field}: {value!r}")

    def change(saved: dict) -> None:
        overrides = saved.get("sampling_overrides")
        if not isinstance(overrides, dict):
            overrides = {}
        entry = overrides.get(repo)
        entry = _overrides(entry, repo, "config.yaml") if entry is not None else {}
        if value is None:
            entry.pop(field, None)
        else:
            entry[field] = _sampling_value(field, value)
        overrides[repo] = entry
        saved["sampling_overrides"] = overrides

    update_server(change)


def clear_sampling_overrides(repo: str) -> None:
    """Drop every override for `repo` ("Use model defaults")."""

    def change(saved: dict) -> None:
        overrides = saved.get("sampling_overrides")
        if isinstance(overrides, dict):
            overrides.pop(repo, None)

    update_server(change)


def sampling_placeholder(field: str, checkpoint: dict) -> str:
    """A Sampling field's placeholder in Settings: the checkpoint's value
    ("1.0 from the model"), or "greedy" when it sets none."""
    value = checkpoint.get(field)
    return "greedy" if value is None else f"{value} from the model"


def parse_sampling(field: str, text: str) -> float | int | None:
    """A Sampling field's text as an override: None when empty (use the
    checkpoint), else the value. ValueError when it isn't valid."""
    text = text.strip()
    if not text:
        return None
    _low, _high, integer = SAMPLING_FIELDS[field]
    number = int(text) if integer else float(text)
    value = _sampling_value(field, number)
    if value is None:
        raise ValueError(f"invalid {field}: {text!r}")
    return value


def effective_sampling(repo: str) -> dict:
    """The sampling a request without any gets: per field, the user's
    override, else the checkpoint's value, else nothing."""
    return {**checkpoint_sampling(repo), **sampling_overrides(repo)}


# Paths whose requests get the model's sampling defaults (#172).
SAMPLING_PATHS = {"chat/completions", "completions"}


def apply_seed(path: str, payload: dict) -> bool:
    """Give a chat request without a `seed` a random one. mlx_vlm samples with
    a fixed seed 0 otherwise, so identical requests repeat word for word at
    any temperature. A client that sends a seed keeps it. Returns whether
    `payload` changed."""
    if path.strip("/") not in SAMPLING_PATHS or "seed" in payload:
        return False
    payload["seed"] = secrets.randbelow(2**31)
    return True


def apply_sampling_defaults(path: str, payload: dict, defaults: dict) -> bool:
    """Fill `defaults` into a chat request that sends no sampling of its own.

    Only on SAMPLING_PATHS, and only when the body has none of
    SAMPLING_FIELDS: a client that sets any of them chose its
    sampling. Returns whether `payload` changed.
    """
    if path.strip("/") not in SAMPLING_PATHS or not defaults:
        return False
    if any(field in payload for field in SAMPLING_FIELDS):
        return False
    payload.update(defaults)
    return True


# Repos the app is downloading right now (from Settings).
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


def is_downloaded(repo: str) -> bool:
    """Whether the repo is fully in the cache and not being downloaded."""
    return not is_downloading(repo) and cache_complete(repo)


# Remote sizes by repo, for this session; only successes are kept.
_remote_sizes: dict[str, int] = {}


def remote_size(repo: str) -> int | None:
    """The repo's total size on the Hub, or None on any error (offline, not
    found). Asks the network: never call it on the main thread."""
    if repo in _remote_sizes:
        return _remote_sizes[repo]
    from snoozy_scribe.models import download_size

    try:
        size = download_size(repo)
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


def voices(tts_repo: str | None, lang: str | None = None) -> list[str]:
    """Known voices for `tts_repo`, for one language or all of them."""
    table = KNOWN_VOICES.get(tts_repo or "", {})
    if lang:
        return list(table.get(lang.lower().split("-")[0], []))
    return [voice for group in table.values() for voice in group]
