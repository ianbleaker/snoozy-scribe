"""The model library: every model on this Mac or added by the user, with
its kind known before any download (#219).

A repo's kind comes from its small JSON files (`config.json`, plus
`preprocessor_config.json` for Whisper and `model.safetensors.index.json`
for vision models), read by `classify`, which is pure. Kinds:

- **speech**: speech to text (Whisper, Parakeet, other ASR); `whisper` is
  set for Whisper checkpoints, which in-process transcription needs.
- **text**: a chat or cleanup model; `vision` is set when it reads images.
- **voice**: text to speech.

A repo whose kind can't be told, or whose layout the engine can't load, is
refused with a reason.
"""

from __future__ import annotations

from typing import NamedTuple

SPEECH = "speech"
TEXT = "text"
VOICE = "voice"
KINDS = (SPEECH, TEXT, VOICE)

UNKNOWN = "Can't tell what kind of model this is."
OLD_WHISPER = "Older MLX Whisper layout; pick the -asr-fp16 version."
MLX_LM_LAYOUT = "Weights are in mlx-lm's text-only layout, which the engine can't load."

PREPROCESSOR = "preprocessor_config.json"
WEIGHT_INDEX = "model.safetensors.index.json"


class Kind(NamedTuple):
    kind: str | None  # SPEECH, TEXT, VOICE, or None when refused
    whisper: bool = False
    vision: bool = False
    refused: str | None = None  # why the engine can't use it


def classify(config: dict | None, files: set[str], weight_keys: list[str] | None) -> Kind:
    """A repo's kind from its `config.json` (None: missing), the file names
    known to be in it, and its safetensors index's weight names (None: no
    index or not read).

    Lowercase substring match on model_type and architectures (and NeMo's
    `target`, the only type field Parakeet's config has): whisper, parakeet
    or asr is speech; tts, voxtral_tts or kokoro is voice; any other config
    with a model_type is text.

    Refused: no config or no model_type; a Whisper repo in the older MLX
    Whisper layout (no `preprocessor_config.json`, so mlx-audio answers
    "Processor not found"); a vision model whose weights are in mlx-lm's
    text-only layout (every key under `model.` or `lm_head`), whose tensors
    mlx_vlm rejects, as with mlx-community/Qwen4-35B-A3B-4bit. A vision
    model without an index counts as loadable.
    """
    if not isinstance(config, dict) or not config.get("model_type"):
        return Kind(None, refused=UNKNOWN)
    model_type = config["model_type"]
    names = [str(model_type), str(config.get("target") or "")]
    architectures = config.get("architectures")
    if isinstance(architectures, list):
        names += [str(a) for a in architectures]
    text = " ".join(names).lower()
    if any(word in text for word in ("whisper", "parakeet", "asr")):
        whisper = model_type == "whisper"
        if whisper and PREPROCESSOR not in files:
            return Kind(SPEECH, whisper=True, refused=OLD_WHISPER)
        return Kind(SPEECH, whisper=whisper)
    if any(word in text for word in ("tts", "voxtral_tts", "kokoro")):
        return Kind(VOICE)
    vision = "vision_config" in config
    if vision and weight_keys and all(key.split(".", 1)[0] in ("model", "lm_head") for key in weight_keys):
        return Kind(TEXT, vision=True, refused=MLX_LM_LAYOUT)
    return Kind(TEXT, vision=vision)


def _weight_keys(index) -> list[str] | None:
    weights = index.get("weight_map") if isinstance(index, dict) else None
    return list(weights) if isinstance(weights, dict) and weights else None


def inspect_cached(repo: str) -> Kind:
    """`classify` on the repo's files in the local Hugging Face cache."""
    from snoozy_scribe.server.models import _cached_json, _is_cached

    config = _cached_json(repo, "config.json")
    files = {PREPROCESSOR} if _is_cached(repo, PREPROCESSOR) else set()
    return classify(config, files, _weight_keys(_cached_json(repo, WEIGHT_INDEX)))


# --- the library ----------------------------------------------------------------

# Old "Other repo id…" lists were per server role (server.added).
ROLE_KINDS = {"stt": SPEECH, "chat": TEXT, "tts": VOICE}
LIBRARY_KEY = "library"
MIGRATED_KEY = "library_migrated"


class Entry(NamedTuple):
    repo: str
    kind: str | None  # None: a cached repo of no known kind ("Other")
    whisper: bool = False
    vision: bool = False
    mlx: bool = True  # False: added with the "not an MLX conversion" warning
    refused: str | None = None  # a cached repo the engine can't load
    cached: bool = False


def _stored() -> list[dict]:
    """The `library` list in data/dictation-state.json: valid entries only."""
    from snoozy_scribe.dictation.state import load_state

    items = load_state().get(LIBRARY_KEY)
    if not isinstance(items, list):
        return []
    return [
        item
        for item in items
        if isinstance(item, dict) and isinstance(item.get("repo"), str) and item["repo"] and item.get("kind") in KINDS
    ]


def _write(items: list[dict]) -> None:
    from snoozy_scribe.dictation.state import update_state

    update_state(**{LIBRARY_KEY: items})


def entries(cached: list[str] | None = None) -> list[Entry]:
    """Every cached repo with its kind, then the added repos that aren't
    cached. `cached` is the cached repo ids when the caller has them (a
    Settings scan); else the cache is scanned."""
    if cached is None:
        from snoozy_scribe.server.models import cached_repos

        cached = [repo.repo_id for repo in cached_repos()]
    stored = {item["repo"]: item for item in _stored()}
    result = []
    for repo in cached:
        kind = inspect_cached(repo)
        item = stored.get(repo, {})
        mlx = item.get("mlx") is not False
        if kind.kind is None and item:
            # Added but its config isn't cached (a partial download): trust the add.
            result.append(_from_item(item, cached=True))
        else:
            result.append(Entry(repo, kind.kind, kind.whisper, kind.vision, mlx, kind.refused, True))
    listed = set(cached)
    result += [_from_item(item) for repo, item in stored.items() if repo not in listed]
    return result


def _from_item(item: dict, cached: bool = False) -> Entry:
    return Entry(
        item["repo"],
        item["kind"],
        item.get("whisper") is True,
        item.get("vision") is True,
        item.get("mlx") is not False,
        None,
        cached,
    )


def choices(kind: str, default: str, whisper: bool = False, cached: list[str] | None = None) -> list[str]:
    """A picker's repos: `default` first, then every library entry of `kind`
    (Whisper only with `whisper`) that the engine can load. No duplicates."""
    picked = [
        e.repo for e in entries(cached) if e.kind == kind and e.refused is None and (e.whisper or not whisper)
    ]
    return list(dict.fromkeys([default, *picked]))


def remember(repo: str, kind: str, whisper: bool = False, vision: bool = False, mlx: bool = True) -> None:
    """Add `repo` to the library (replacing an earlier entry for it)."""
    items = [item for item in _stored() if item["repo"] != repo]
    items.append({"repo": repo, "kind": kind, "whisper": whisper, "vision": vision, "mlx": mlx})
    _write(items)


def forget(repo: str) -> None:
    """Drop `repo` from the added entries (a cached copy stays listed)."""
    items = _stored()
    kept = [item for item in items if item["repo"] != repo]
    if len(kept) != len(items):
        _write(kept)


def migrate() -> None:
    """Once: move the old per-role "Other repo id…" lists (server.added) into
    the library, with stt as speech, chat as text and tts as voice."""
    from snoozy_scribe.dictation.state import load_state, update_state

    state = load_state()
    if state.get(MIGRATED_KEY) is True:
        return
    server = state.get("server") if isinstance(state.get("server"), dict) else {}
    added = server.get("added")
    items = _stored()
    known = {item["repo"] for item in items}
    if isinstance(added, dict):
        for role, repos in added.items():
            kind = ROLE_KINDS.get(role)
            if kind is None or not isinstance(repos, list):
                continue
            for repo in repos:
                if not isinstance(repo, str) or not repo or repo in known:
                    continue
                found = inspect_cached(repo)
                cached_ok = found.kind == kind
                items.append(
                    {
                        "repo": repo,
                        "kind": kind,
                        "whisper": found.whisper if cached_ok else False,
                        "vision": found.vision if cached_ok else False,
                        "mlx": True,
                    }
                )
                known.add(repo)
    server.pop("added", None)
    changes = {LIBRARY_KEY: items, MIGRATED_KEY: True}
    if "server" in state:
        changes["server"] = server
    update_state(**changes)
