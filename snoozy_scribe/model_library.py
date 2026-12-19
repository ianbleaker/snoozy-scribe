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

import contextlib
import contextvars
import logging
from collections.abc import Iterable, Iterator, Mapping
from typing import NamedTuple

from snoozy_scribe import model_catalog

log = logging.getLogger(__name__)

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
LEGACY_WHISPER_MIGRATED_KEY = "legacy_whisper_migrated"
# A Settings scan's {repo: kind} while entries() or a Settings refresh
# resolves models, so kind_of answers from it instead of reading the cache.
_scan_kinds: contextvars.ContextVar[Mapping[str, Kind] | None] = contextvars.ContextVar("scan_kinds", default=None)
# Repos in the older MLX Whisper layout, which the engine can't load, and
# their HF-layout twins (#199).
LEGACY_TWINS = {"mlx-community/whisper-large-v3-turbo": "mlx-community/whisper-large-v3-turbo-asr-fp16"}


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


@contextlib.contextmanager
def scan_kinds(kinds: Mapping[str, Kind] | None) -> Iterator[None]:
    """Within the block, kind_of answers from a scan's {repo: kind} (a repo
    it doesn't hold isn't cached) instead of reading the cache. None: read
    the cache as usual."""
    token = _scan_kinds.set(kinds)
    try:
        yield
    finally:
        _scan_kinds.reset(token)


def entries(cached: Iterable[str] | Mapping[str, Kind] | None = None) -> list[Entry]:
    """Every cached repo with its kind, then the added repos that aren't
    cached, then the repos a feature uses that are neither (wanted_models,
    #199), so a used model is listed even before it is downloaded or after
    it is deleted. `cached` is the cached repo ids when the caller has them,
    or a Settings scan's {repo: kind} (classified on its worker, so a
    refresh reads no files); None scans the cache."""
    if cached is None:
        from snoozy_scribe.server.models import cached_repos

        cached = [repo.repo_id for repo in cached_repos()]
    scanned = isinstance(cached, Mapping)
    kinds = cached if scanned else {}
    cached = list(cached)
    stored = {item["repo"]: item for item in _stored()}
    result = []
    for repo in cached:
        kind = kinds.get(repo) or inspect_cached(repo)
        item = stored.get(repo, {})
        mlx = item.get("mlx") is not False
        if kind.kind is None and item:
            # Added but its config isn't cached (a partial download): trust the add.
            result.append(_from_item(item, cached=True))
        else:
            result.append(Entry(repo, kind.kind, kind.whisper, kind.vision, mlx, kind.refused, True))
    listed = set(cached)
    result += [_from_item(item) for repo, item in stored.items() if repo not in listed]
    listed |= set(stored)
    # With a scan's kinds, resolving the features' models reads no files.
    with scan_kinds(kinds if scanned else None):
        wanted = wanted_models()
    # An uncached repo's vision is unknown, unless the catalog knows it.
    result += [
        Entry(repo, kind, whisper, vision=bool((found := model_catalog.pick(repo)) and found.vision))
        for repo, kind, whisper in wanted
        if repo not in listed
    ]
    return result


def wanted_models() -> list[tuple[str, str, bool]]:
    """(repo, kind, whisper) for each feature's effective model, whether its
    default or the user's pick: dictation's speech and cleanup (when on)
    models, transcription's Whisper, transcript cleanup's, the Chat window's
    default and each enabled Sharing role's. One per repo, in that order; a
    repo wanted both as a Whisper and as any speech model counts as Whisper."""
    from snoozy_scribe import models as local_models
    from snoozy_scribe import settings_store
    from snoozy_scribe.server import models

    config = settings_store.effective_config_or_empty()
    speech, cleanup = local_models.dictation_models(config)
    wanted = [
        (speech, SPEECH, False),
        (cleanup, TEXT, False),
        (local_models.transcription_model(config), SPEECH, True),
        (local_models.transcript_cleanup_model(config), TEXT, False),
        (chat_default(), TEXT, False),
    ]
    wanted += [(models.assigned(role), ROLE_KINDS[role], False) for role in models.ROLES if models.endpoint_enabled(role)]
    found: dict[str, tuple[str, str, bool]] = {}
    for repo, kind, whisper in wanted:
        if not repo:
            continue
        if repo in found:
            first = found[repo]
            found[repo] = (repo, first[1], first[2] or (whisper and first[1] == kind))
        else:
            found[repo] = (repo, kind, whisper)
    return list(found.values())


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


def kind_of(repo: str) -> Kind | None:
    """`repo`'s kind from its cached config, else from its library entry;
    None when neither tells."""
    scan = _scan_kinds.get()
    # In a scan, a repo it doesn't hold isn't cached.
    found = (scan.get(repo) or Kind(None)) if scan is not None else inspect_cached(repo)
    if found.kind is not None:
        return found
    for item in _stored():
        if item["repo"] == repo:
            return Kind(item["kind"], item.get("whisper") is True, item.get("vision") is True)
    return None


def choices(
    kind: str, default: str, whisper: bool = False, cached: Iterable[str] | Mapping[str, Kind] | None = None
) -> list[str]:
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


def remember_pick(repo: str) -> None:
    """Add a catalog pick to the library as text, with the catalog's vision
    flag and no Hub check (the catalog vouches for its kind). An entry
    already in the library is kept as it is."""
    found = model_catalog.pick(repo)
    if found is None:
        raise ValueError(f"{repo} is not in the model catalog")
    if any(item["repo"] == repo for item in _stored()):
        return
    remember(repo, TEXT, vision=found.vision)


def recommended_entries(cached: Iterable[str] | Mapping[str, Kind] | None = None) -> list[Entry]:
    """The catalog picks that fit this Mac and aren't listed by
    `entries(cached)`, in catalog order."""
    listed = {entry.repo for entry in entries(cached)}
    return [Entry(p.repo, TEXT, vision=p.vision) for p in model_catalog.fits() if p.repo not in listed]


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


# --- adding a model -------------------------------------------------------------

KIND_LABELS = {SPEECH: "Speech", TEXT: "Text", VOICE: "Voice"}
NOT_MLX = "Not an MLX conversion; it may not load."
NEEDS_WHISPER = "Transcription needs a Whisper model."
NETWORK = "Couldn't reach Hugging Face; check the connection."


class CheckError(Exception):
    """A repo couldn't be checked; the message is shown to the user."""


def _download_json(repo: str, filename: str, cache: str):
    import json

    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, filename, cache_dir=cache)
    with open(path) as f:
        return json.load(f)


def inspect_remote(repo: str) -> tuple[Kind, int | None, bool]:
    """A Hub repo's kind, total size and whether it has the `mlx` tag, from
    its file list and small JSON files, before any download. The JSON goes
    to a scratch cache, never the real one: a refused repo must not show up
    in the library as a cached "Other" entry. Asks the network: never call
    it on the main thread. Raises CheckError."""
    import tempfile

    from huggingface_hub import HfApi
    from huggingface_hub.errors import GatedRepoError, HFValidationError, RepositoryNotFoundError

    try:
        info = HfApi().model_info(repo, files_metadata=True)
        siblings = info.siblings or []
        files = {s.rfilename for s in siblings}
        sizes = [s.size for s in siblings if s.size is not None]
        size = sum(sizes) if sizes else None
        mlx = "mlx" in (info.tags or []) or getattr(info, "library_name", None) == "mlx"
        config = index = None
        with tempfile.TemporaryDirectory(prefix="snoozy-scribe-add-") as cache:
            if "config.json" in files:
                config = _download_json(repo, "config.json", cache)
            if isinstance(config, dict) and "vision_config" in config and WEIGHT_INDEX in files:
                index = _download_json(repo, WEIGHT_INDEX, cache)
    except GatedRepoError:
        raise CheckError(f"{repo} is gated; accept its terms on huggingface.co and log in with hf auth login.")
    except RepositoryNotFoundError:
        raise CheckError(f"Not found: {repo}")
    except HFValidationError:
        raise CheckError(f"Not a Hugging Face repo id: {repo}")
    except ValueError:
        # Unreadable JSON: a repo problem, not the network's.
        return Kind(None, refused=UNKNOWN), None, False
    except Exception as e:
        log.info("models: couldn't check %s: %s", repo, e)
        raise CheckError(NETWORK)
    return classify(config, files, _weight_keys(index)), size, mlx


def mismatch(found: Kind, want_kind: str | None, whisper: bool = False) -> str | None:
    """Why a picker that needs `want_kind` (Whisper with `whisper`) can't use
    a model of kind `found`, or None when it can."""
    if found.refused is not None:
        return found.refused
    if want_kind is not None and found.kind != want_kind:
        return f"This is a {KIND_LABELS[found.kind]} model; this picker needs a {KIND_LABELS[want_kind]} model."
    if whisper and not found.whisper:
        return NEEDS_WHISPER
    return None


def add(repo: str, want_kind: str | None = None, whisper: bool = False) -> tuple[Entry | None, str | None]:
    """Check `repo` on the Hub and add it to the library. Returns the entry
    (None when refused) and a message for the warning line: why it was
    refused, or that it may not load. Asks the network."""
    repo = repo.strip()
    try:
        found, size, mlx = inspect_remote(repo)
    except CheckError as e:
        return None, str(e)
    return accept(repo, found, size, mlx, want_kind, whisper)


def accept(
    repo: str, found: Kind, size: int | None, mlx: bool, want_kind: str | None = None, whisper: bool = False
) -> tuple[Entry | None, str | None]:
    """`add`'s second half, on `inspect_remote`'s result: refuse, or
    remember the repo. Writes the state file: Settings calls it on the main
    thread."""
    problem = mismatch(found, want_kind, whisper)
    if problem is not None:
        return None, problem
    if size is not None:
        from snoozy_scribe.server import models

        models._remote_sizes[repo] = size
    remember(repo, found.kind, found.whisper, found.vision, mlx)
    entry = Entry(repo, found.kind, found.whisper, found.vision, mlx)
    return entry, None if mlx else NOT_MLX


# --- uses -------------------------------------------------------------------------


def used_by(repo: str) -> list[str]:
    """What uses `repo`, as labels: Dictation (its speech or cleanup model),
    Transcription, Transcript cleanup, Chat (the Chat window's default) and
    Sharing (an enabled server role assigned to it). From the effective
    config and the saved choices."""
    from snoozy_scribe import models as local_models
    from snoozy_scribe import settings_store
    from snoozy_scribe.server import models

    config = settings_store.effective_config_or_empty()
    labels = []
    if repo in local_models.dictation_models(config):
        labels.append("Dictation")
    if local_models.transcription_model(config) == repo:
        labels.append("Transcription")
    if local_models.transcript_cleanup_model(config) == repo:
        labels.append("Transcript cleanup")
    if chat_default() == repo:
        labels.append("Chat")
    if any(models.assigned(role) == repo and models.endpoint_enabled(role) for role in models.ROLES):
        labels.append("Sharing")
    return labels


def migrate_legacy_whisper() -> None:
    """Once: a `whisper_model` or `dictation.whisper_model` naming a legacy
    repo becomes its twin in config.yaml; then a legacy repo that isn't
    cached leaves the library."""
    from snoozy_scribe import settings_store
    from snoozy_scribe.dictation.state import load_state, update_state
    from snoozy_scribe.server.models import _is_cached

    if load_state().get(LEGACY_WHISPER_MIGRATED_KEY) is True:
        return
    config = settings_store.effective_config_or_empty()
    dictation = config.get("dictation") if isinstance(config.get("dictation"), dict) else {}
    for value, section in ((config.get("whisper_model"), None), (dictation.get("whisper_model"), "dictation")):
        if value in LEGACY_TWINS:
            settings_store.set_override("whisper_model", LEGACY_TWINS[value], section)
            key = f"{section}.whisper_model" if section else "whisper_model"
            log.info("%s %s is the older MLX Whisper layout; using %s", key, value, LEGACY_TWINS[value])
    for legacy in LEGACY_TWINS:
        if not _is_cached(legacy, "config.json"):
            forget(legacy)
    update_state(**{LEGACY_WHISPER_MIGRATED_KEY: True})


def models_in_use() -> list[str]:
    """The models that load on the engines when used, for the memory total:
    each enabled server role's, dictation's speech and cleanup models, and
    the Chat window's default. Transcription's Whisper isn't one: it decodes
    in the transcribe process."""
    from snoozy_scribe import models as local_models
    from snoozy_scribe import settings_store
    from snoozy_scribe.server import models

    repos = [models.assigned(role) for role in models.ROLES if models.endpoint_enabled(role)]
    repos += list(local_models.dictation_models(settings_store.effective_config_or_empty()))
    repos.append(chat_default())
    return list(dict.fromkeys(repo for repo in repos if repo))


def chat_default() -> str | None:
    """The Chat window's default model."""
    from snoozy_scribe import chat_client

    return chat_client.default_model()
