"""Which model serves each role, where the models live, and whether they fit.

Clients name a role (`chat`, `stt`, `tts`) instead of a model; `assigned()`
maps it to a Hugging Face repo. Engine models live in the Hugging Face hub
cache shared with other MLX tools (snoozy_scribe.models.cache_dir), like
every other model the app uses. Nothing here downloads: a role whose model isn't cached is reported
as such and the gateway refuses it.

Config is read on every call, so edits to config.yaml's `server:` section
apply without a restart.
"""

from __future__ import annotations

import functools
import logging
import os
import secrets
import threading
from collections.abc import Callable
from pathlib import Path

from snoozy_scribe import paths
from snoozy_scribe.config import ConfigError, load_config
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
    try:
        config = load_config(paths.DEFAULT_CONFIG_PATH)
    except ConfigError as e:
        log.warning("model server: ignoring config: %s", e)
        return {}
    section = config.get("server")
    return section if isinstance(section, dict) else {}


def server_state() -> dict:
    """The `server` dict in data/dictation-state.json (menu and Settings choices)."""
    section = load_state().get("server")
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
    """A server choice: Settings/menu state > config.yaml `server:` > default.

    `key` is a key or a path into nested dicts (`("endpoints", "chat")`).
    `coerce` converts the found value; `config_coerce`, when given, converts
    a config.yaml value instead (a stricter check for security settings).
    """
    path = (key,) if isinstance(key, str) else key
    value = _lookup(server_state(), path)
    if value is not _MISSING:
        return coerce(value)
    value = _lookup(server_config(), path)
    if value is not _MISSING:
        return (config_coerce or coerce)(value)
    return default


def update_server_state(change: Callable[[dict], None]) -> None:
    """Apply `change(server_dict)` to the saved `server` state and write it whole."""
    saved = server_state()
    change(saved)
    update_state(server=saved)


def _is_true(value) -> bool:
    # config.yaml security switches count only as a real `true`, so a
    # stray `lan_access: "yes"` stays off.
    return value is True


def enabled() -> bool:
    """Whether the gateway should run: menu choice > config.yaml > off."""
    return server_choice("enabled", bool, False)


def port() -> int:
    """The gateway's port: Settings choice > config.yaml > DEFAULT_PORT."""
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
    """`allowed_origins` (Settings choice > config.yaml > none): exact browser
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
    (Settings choice > config.yaml), else the port after `port`."""
    try:
        return int(server_choice("lan_port", int, port() + 1))
    except (TypeError, ValueError):
        return port() + 1


def idle_minutes() -> float:
    """Idle time before the engine stops: Settings choice > config.yaml >
    DEFAULT_IDLE_MINUTES. SNOOZY_SERVER_IDLE_MINUTES overrides both (testing)."""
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


def _role_minutes(value, role: str, source: str) -> float | str | None:
    """A role_idle_minutes value: positive minutes, NEVER or PINNED; None
    (with a warning) for anything else."""
    if value in (NEVER, PINNED):
        return value
    if not isinstance(value, bool) and isinstance(value, (int, float)) and 0 < value < float("inf"):
        return float(value)
    log.warning("model server: ignoring role_idle_minutes.%s %r in %s", role, value, source)
    return None


def role_idle_minutes(role: str) -> float | str | None:
    """`role`'s own idle setting (#164): minutes, NEVER, PINNED, or None when it has
    none (it uses idle_minutes()). Settings state > config.yaml."""
    return server_choice(
        ("role_idle_minutes", role),
        lambda value: _role_minutes(value, role, "Settings"),
        None,
        config_coerce=lambda value: _role_minutes(value, role, "config.yaml"),
    )


def role_idle_timeout(role: str) -> float | None:
    """Seconds `role`'s model may sit idle before it unloads; None = never.
    A role without a valid value of its own uses idle_minutes()."""
    value = role_idle_minutes(role)
    if value in (NEVER, PINNED):
        return None
    if value is None:
        return idle_minutes() * 60
    return value * 60


def role_pinned(role: str) -> bool:
    """Whether `role`'s model is kept loaded (#165): its idle setting is
    PINNED and its endpoint is on."""
    return role_idle_minutes(role) == PINNED and endpoint_enabled(role)


def set_role_idle_minutes(role: str, value: float | str | None) -> None:
    """Save `role`'s idle setting: minutes, NEVER or PINNED; None removes it
    (use the default)."""
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}")
    if value is not None and _role_minutes(value, role, "Settings") is None:
        raise ValueError(f"invalid idle minutes for {role}: {value!r}")

    def change(saved: dict) -> None:
        roles = saved.get("role_idle_minutes")
        roles = roles if isinstance(roles, dict) else {}
        if value is None:
            roles.pop(role, None)
        else:
            roles[role] = value
        if roles:
            saved["role_idle_minutes"] = roles
        else:
            saved.pop("role_idle_minutes", None)

    update_server_state(change)


def allow_over_memory() -> bool:
    """Whether to load models over MEMORY_LIMIT: Settings choice > config.yaml > no."""
    return server_choice("allow_over_memory", bool, False, config_coerce=_is_true)


# Endpoints Settings › Model Server can turn off, with their labels.
ENDPOINTS = {
    "chat": "Chat",
    "stt": "Speech to text",
    "tts": "Text to speech",
    "scribe_dictation": "Scribe dictation",
    "scribe_transcription": "Scribe audio file transcription",
}


def endpoint_enabled(name: str) -> bool:
    """Whether an endpoint answers: Settings choice > config.yaml > on."""
    return server_choice(("endpoints", name), bool, True)


def set_endpoint_enabled(name: str, on: bool) -> None:
    def change(saved: dict) -> None:
        endpoints = saved.get("endpoints") if isinstance(saved.get("endpoints"), dict) else {}
        endpoints[name] = on
        saved["endpoints"] = endpoints

    update_server_state(change)


def endpoint_disabled_message(name: str) -> str:
    return f"The {ENDPOINTS[name]} endpoint is turned off in Settings › Model Server."


def lan_access() -> bool:
    """Whether other devices may reach the gateway: Settings choice > config.yaml > no."""
    return server_choice("lan_access", bool, False, config_coerce=_is_true)


def api_key() -> str | None:
    """The LAN API key, or None before the first LAN start."""
    key = server_state().get("api_key")
    return key if isinstance(key, str) and key else None


def ensure_api_key() -> str:
    """The API key, generated and saved the first time it's needed."""
    key = api_key()
    if key is None:
        key = regenerate_api_key()
    return key


def regenerate_api_key() -> str:
    key = secrets.token_urlsafe(32)
    update_server_state(lambda saved: saved.update(api_key=key))
    return key


def added(role: str) -> list[str]:
    """Repo ids the user added to `role`'s choices with "Other repo id…"."""
    section = server_state().get("added")
    repos = section.get(role) if isinstance(section, dict) else None
    return [r for r in repos if isinstance(r, str) and r] if isinstance(repos, list) else []


def add_to_choices(saved: dict, role: str, repo: str) -> None:
    """Add `repo` to `role`'s "Other repo id…" ids in the server state
    `saved` (moved to the end if it's there)."""
    section = saved.get("added") if isinstance(saved.get("added"), dict) else {}
    section[role] = [*(r for r in section.get(role, []) if r != repo), repo]
    saved["added"] = section


def add_choice(role: str, repo: str) -> None:
    """Add `repo` to `role`'s choices, as Model Server's "Other repo id…" does."""
    update_server_state(lambda saved: add_to_choices(saved, role, repo))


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


def engine_cant_load(repo: str) -> bool:
    """Whether a cached checkpoint is one the engine refuses: a Whisper repo
    in mlx-whisper's layout (no `preprocessor_config.json`, so mlx-audio
    answers "Processor not found"), or a vision-language model whose weights
    are in mlx-lm's text-only layout (every key under `model.` or
    `lm_head`). mlx_vlm rejects all of the latter's tensors, as with
    mlx-community/Qwen4-35B-A3B-4bit (converted with an mlx-lm PR); its own
    conversions put them under `language_model.`/`vision_tower.`. Anything
    it can't tell counts as loadable."""
    config = _cached_json(repo, "config.json")
    if isinstance(config, dict) and config.get("model_type") == "whisper":
        return not _is_cached(repo, "preprocessor_config.json")
    if not isinstance(config, dict) or "vision_config" not in config:
        return False
    index = _cached_json(repo, "model.safetensors.index.json")
    weights = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weights, dict) or not weights:
        return False
    return all(key.split(".", 1)[0] in ("model", "lm_head") for key in weights)


def role_choices(role: str, cached_repos) -> list[str]:
    """`role`'s popup entries, before None and Other: the default, cached
    repos guessed to serve it (minus checkpoints the engine can't load),
    then the user's added ids. No duplicates."""
    choices = [default_model(role)]
    choices += [repo for repo in cached_repos if guess_role(repo) == role and not engine_cant_load(repo)]
    choices += added(role)
    # A drafter's config has a model_type too, but it can't serve a role.
    drafters = set(KNOWN_DRAFTERS.values())
    return [repo for repo in dict.fromkeys(choices) if repo not in drafters]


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
    """The user's sampling overrides for `repo` (Settings state > config.yaml
    `server.sampling_overrides`, per repo). Invalid fields are logged and
    dropped."""
    return server_choice(
        ("sampling_overrides", repo),
        lambda value: _overrides(value, repo, "Settings"),
        {},
        config_coerce=lambda value: _overrides(value, repo, "config.yaml"),
    )


def set_sampling_override(repo: str, field: str, value: float | int | None) -> None:
    """Set (or with None, clear) one sampling override for `repo`. Clearing
    the last one keeps an empty entry, so config.yaml's overrides for the repo
    don't come back."""
    if field not in SAMPLING_FIELDS:
        raise ValueError(f"unknown sampling field {field!r}")
    if value is not None and _sampling_value(field, value) is None:
        raise ValueError(f"invalid {field}: {value!r}")

    def change(saved: dict) -> None:
        overrides = saved.get("sampling_overrides")
        if not isinstance(overrides, dict):
            overrides = {}
        entry = overrides.get(repo)
        entry = dict(entry) if isinstance(entry, dict) else sampling_overrides(repo)
        if value is None:
            entry.pop(field, None)
        else:
            entry[field] = _sampling_value(field, value)
        overrides[repo] = entry
        saved["sampling_overrides"] = overrides

    update_server_state(change)


def clear_sampling_overrides(repo: str) -> None:
    """Drop every override for `repo` ("Use model defaults"), config's too."""

    def change(saved: dict) -> None:
        overrides = saved.get("sampling_overrides")
        if not isinstance(overrides, dict):
            overrides = {}
        overrides[repo] = {}
        saved["sampling_overrides"] = overrides

    update_server_state(change)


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


# Speculative drafters (#193): chat model -> the drafter its engine child
# loads (MLX_VLM_DRAFT_MODEL). Only pairs measured faster on Scribe's engine
# belong here (analysis/speculative-drafting-m1.md in the companion repo):
# on M1 Max every drafter tried slowed the MoE chat models (Qwen4-35B-A3B,
# gemma-4-26B-A4B) down, while the dense 12B gained 18-45%.
KNOWN_DRAFTERS: dict[str, str] = {
    "mlx-community/gemma-4-12B-it-4bit": "mlx-community/gemma-4-12B-it-assistant-4bit",
}


def drafter_for(repo: str) -> str | None:
    """The measured drafter for `repo`, whether or not it's on or downloaded."""
    return KNOWN_DRAFTERS.get(repo)


def _drafting_flag(value, repo: str, source: str) -> bool:
    if isinstance(value, bool):
        return value
    log.warning("model server: ignoring drafting for %s in %s: %r is not true or false", repo, source, value)
    return True


def drafting_enabled(repo: str) -> bool:
    """Whether the user lets `repo` draft (Settings state > config.yaml
    `server.drafting`, per repo). On by default; only matters for a repo
    in KNOWN_DRAFTERS."""
    return server_choice(
        ("drafting", repo),
        lambda value: _drafting_flag(value, repo, "Settings"),
        True,
        config_coerce=lambda value: _drafting_flag(value, repo, "config.yaml"),
    )


def set_drafting_enabled(repo: str, on: bool) -> None:
    def change(saved: dict) -> None:
        drafting = saved.get("drafting")
        drafting = dict(drafting) if isinstance(drafting, dict) else {}
        drafting[repo] = bool(on)
        saved["drafting"] = drafting

    update_server_state(change)


def active_drafter(repo: str) -> str | None:
    """The drafter `repo`'s engine loads: a known one, turned on and
    downloaded. A missing drafter means no drafting, not an error: the
    engine runs offline and would fail to load it."""
    drafter = drafter_for(repo)
    if drafter is None or not drafting_enabled(repo) or not is_downloaded(drafter):
        return None
    return drafter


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
