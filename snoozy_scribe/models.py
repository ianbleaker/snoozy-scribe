"""Where models live, download progress and the disk-space check.

Every model (dictation, audio file transcription, transcript cleanup and the
model server) is downloaded into the shared Hugging Face hub cache named by
`cache_dir()`. Copies an older version downloaded into `model_dir`
(data/models) are still read in place until deleted in Settings › Models.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
from collections.abc import Callable
from pathlib import Path

from snoozy_scribe import paths
from snoozy_scribe.config import setting
from snoozy_scribe.local_llm import DEFAULT_DICTATION_CLEANUP_MODEL, DEFAULT_TRANSCRIPT_CLEANUP_MODEL
from snoozy_scribe.settings_store import effective_config_or_empty

log = logging.getLogger(__name__)

# Headroom over the summed repo file sizes for the disk-space check.
DISK_MARGIN = 1.10

# The cleanup model config.example.yaml used to seed, uncommented, into new
# users' config.yaml (#199). A base config holding exactly this is read as
# unset, so the new default reaches them; a Settings pick of it is honoured.
OLD_SEEDED_CLEANUP_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
_seeded_logged: set[str] = set()


def _seeded_value(section: str, key: str, model: str | None, default: str, default_config: bool) -> bool:
    """Whether `model` is the old seeded cleanup repo coming from config.yaml
    (not from a Settings override) on the default config path; logs once."""
    if not default_config or model != OLD_SEEDED_CLEANUP_MODEL:
        return False
    from snoozy_scribe import settings_store

    # Only a Settings pick of this same repo makes it the user's choice; with
    # another pick, a config holding the old repo is the base config (as in
    # Settings' "default" label).
    saved = settings_store.overrides().get(section)
    if isinstance(saved, dict) and saved.get(key) == model:
        return False
    base = settings_store.base_config().get(section)
    if not isinstance(base, dict) or base.get(key) != model:
        return False
    if f"{section}.{key}" not in _seeded_logged:
        _seeded_logged.add(f"{section}.{key}")
        log.info("ignoring %s.%s %s from the seeded config; using %s", section, key, model, default)
    return True


def _cant_use(repo: str, kind: str, whisper: bool = False) -> str | None:
    """Why `repo` can't serve as a `kind` model, from its cached config (or
    its library entry); None when it can, or when nothing tells."""
    from snoozy_scribe import model_library

    twin = model_library.LEGACY_TWINS.get(repo)
    if twin is not None:
        # Known even when not cached, so a stale setting never loads it (#199).
        return f"Older MLX Whisper layout; use {twin}."
    found = model_library.kind_of(repo)
    return None if found is None else model_library.mismatch(found, kind, whisper)


def transcription_model(config: dict) -> str:
    """Audio file transcription's Whisper repo: `whisper_model`, else the
    model server's stt default. A repo whose cached kind isn't a loadable
    Whisper (a value set in config.yaml, or the older MLX Whisper layout)
    gives the default, with a warning; config isn't rewritten."""
    from snoozy_scribe.model_library import SPEECH
    from snoozy_scribe.server import models as server_models

    default = server_models.default_model("stt")
    model = config.get("whisper_model")
    if not model:
        return default
    problem = _cant_use(model, SPEECH, whisper=True)
    if problem is not None:
        log.warning("whisper_model %s can't be used (%s); using %s", model, problem, default)
        return default
    return model


def dictation_models(config: dict) -> tuple[str, str | None]:
    """Dictation's (speech repo, cleanup repo or None when cleanup is off).

    Speech: `dictation.whisper_model`, else the model server's stt default
    (the top-level `whisper_model` is Transcription's own setting, so it
    isn't inherited). Cleanup: `dictation.cleanup_model`, else local_llm's
    default (the old seeded repo in config.yaml counts as unset, #199). A repo whose cached kind doesn't fit gives the default, with a
    warning (see dictation_speech_notice).
    """
    from snoozy_scribe.model_library import SPEECH, TEXT
    from snoozy_scribe.server.models import default_model

    dictation = config.get("dictation") if isinstance(config.get("dictation"), dict) else {}
    speech = dictation.get("whisper_model") or default_model("stt")
    problem = _cant_use(speech, SPEECH)
    if problem is not None:
        log.warning("dictation.whisper_model %s can't be used (%s); using %s", speech, problem, default_model("stt"))
        speech = default_model("stt")
    if not setting(config, "cleanup", "dictation"):
        return speech, None
    cleanup = dictation.get("cleanup_model")
    if not cleanup or _seeded_value("dictation", "cleanup_model", cleanup, DEFAULT_DICTATION_CLEANUP_MODEL, True):
        cleanup = DEFAULT_DICTATION_CLEANUP_MODEL
    problem = _cant_use(cleanup, TEXT)
    if problem is not None:
        log.warning("dictation.cleanup_model %s can't be used (%s); using %s", cleanup, problem, DEFAULT_DICTATION_CLEANUP_MODEL)
        cleanup = DEFAULT_DICTATION_CLEANUP_MODEL
    return speech, cleanup


def transcript_cleanup_model(config: dict, *, default_config: bool = True) -> str:
    """Transcript cleanup's text repo: `transcript_cleanup.model`, else
    local_llm's transcript default. A repo whose cached kind doesn't fit
    gives the default, with a warning; config isn't rewritten. With
    `default_config` (the run reads the default config.yaml), the old seeded
    repo in config.yaml counts as unset (#199); another --config file's
    value is always honoured."""
    from snoozy_scribe.model_library import TEXT

    section = config.get("transcript_cleanup") if isinstance(config.get("transcript_cleanup"), dict) else {}
    model = section.get("model")
    if not model or _seeded_value("transcript_cleanup", "model", model, DEFAULT_TRANSCRIPT_CLEANUP_MODEL, default_config):
        model = DEFAULT_TRANSCRIPT_CLEANUP_MODEL
    problem = _cant_use(model, TEXT)
    if problem is not None:
        log.warning(
            "transcript_cleanup.model %s can't be used (%s); using %s", model, problem, DEFAULT_TRANSCRIPT_CLEANUP_MODEL
        )
        return DEFAULT_TRANSCRIPT_CLEANUP_MODEL
    return model


def dictation_speech_notice(config: dict) -> str | None:
    """The notice when dictation's chosen speech model can't be used (so
    dictation_models gave the default instead), else None."""
    from snoozy_scribe.model_library import SPEECH

    dictation = config.get("dictation") if isinstance(config.get("dictation"), dict) else {}
    model = dictation.get("whisper_model")
    if not model or _cant_use(model, SPEECH) is None:
        return None
    return f"Speech model {model} isn't available, so dictation uses the default; pick one in Settings › Dictation."


def cache_dir() -> tuple[Path, str]:
    """The hub cache models are downloaded into, and where that choice came from."""
    config = effective_config_or_empty()
    if config.get("model_cache_dir"):
        return paths.resolve(config["model_cache_dir"]), "model_cache_dir"
    server = config.get("server")
    if isinstance(server, dict) and server.get("model_cache_dir"):
        return paths.resolve(server["model_cache_dir"]), "server.model_cache_dir"
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser(), "HF_HUB_CACHE"
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub", "HF_HOME"
    return Path.home() / ".cache/huggingface/hub", "default"


def repo_folder(repo: str) -> Path:
    """The repo's folder in the hub cache (it may not exist)."""
    return cache_dir()[0] / ("models--" + repo.replace("/", "--"))


def _cached_snapshot(repo: str) -> Path | None:
    """The snapshot folder of a fully downloaded repo in the hub cache, or None.

    config.json lands early, so a download in progress, or a cancelled one
    (its blobs/<hash>.<random>.incomplete files are left to resume from),
    doesn't count. A resumed download can leave an empty .incomplete beside
    its finished blob, so only one whose blob is missing counts. The folder
    is config.json's: snapshot_download(local_files_only=True) refuses
    snapshots that other MLX tools fetched with allow_patterns.
    """
    from huggingface_hub import try_to_load_from_cache

    found = try_to_load_from_cache(repo, "config.json", cache_dir=cache_dir()[0])
    if not isinstance(found, str):
        return None
    blobs = repo_folder(repo) / "blobs"
    if any(not (blobs / part.name.split(".")[0]).exists() for part in blobs.glob("*.incomplete")):
        return None
    return Path(found).parent


def cache_complete(repo: str) -> bool:
    """Whether the repo is fully in the hub cache."""
    return _cached_snapshot(repo) is not None


def legacy_model_dir() -> Path:
    """The folder older versions downloaded models into (config `model_dir`)."""
    return paths.resolve(effective_config_or_empty().get("model_dir", paths.DEFAULT_MODEL_DIR))


def local_model_path(repo: str) -> Path | None:
    """The repo's local folder: the hub cache snapshot, else a complete copy
    in the legacy folder, else None. Never touches the network."""
    snapshot = _cached_snapshot(repo)
    if snapshot is not None:
        return snapshot
    legacy = legacy_model_dir()
    if model_is_complete(repo, legacy):
        return model_target_dir(repo, legacy)
    return None


class NotEnoughDiskSpace(OSError):
    def __init__(self, needed: int, free: int) -> None:
        super().__init__(f"needs {needed} bytes, {free} free")
        self.needed = needed
        self.free = free


def model_target_dir(model_repo: str, model_dir: Path) -> Path:
    return model_dir / model_repo.split("/")[-1]


def model_is_complete(model_repo: str, model_dir: Path) -> bool:
    """True when the model folder has files and no download in progress.

    snapshot_download keeps unfinished files as `*.incomplete` under the
    folder's `.cache/huggingface/download/` until each one completes, so an
    interrupted download isn't mistaken for a finished one (and resumes).
    """
    target_dir = model_target_dir(model_repo, model_dir)
    if not target_dir.is_dir() or not any(p for p in target_dir.iterdir() if p.name != ".cache"):
        return False
    pending = target_dir / ".cache" / "huggingface" / "download"
    return not (pending.is_dir() and any(pending.rglob("*.incomplete")))


def _dry_run_files(repo: str, cache: Path | str | None) -> list:
    """snapshot_download's dry run for `repo`: one entry per file, with
    `file_size` and `is_cached`. Asks the network; raises on error."""
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, cache_dir=cache, dry_run=True)


def download_size(model_repo: str) -> int:
    """Total size in bytes of the repo's files on the Hub. Raises on error."""
    return sum(f.file_size or 0 for f in _dry_run_files(model_repo, cache_dir()[0]))


def check_disk_space(needed: int, path: Path) -> None:
    """Raise NotEnoughDiskSpace if the volume holding `path` has less than
    `needed` bytes times DISK_MARGIN free."""
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    needed = int(needed * DISK_MARGIN)
    if free < needed:
        raise NotEnoughDiskSpace(needed, free)


# snapshot_download's name for its bytes-written ("Reconstructing") bar.
RECONSTRUCT_BAR = "huggingface_hub.snapshot_download"


def progress_tqdm(on_progress: Callable[[int, int], None], *, bar: str) -> type:
    """A silent tqdm class for snapshot_download's `tqdm_class`.

    snapshot_download creates two byte bars from it: the network transfer bar
    ("Downloading bytes", only fed by Xet downloads) and the bytes-written bar,
    which every file download feeds. Only the bytes-written bar is reported,
    as `on_progress(done_bytes, total_bytes)`; its total grows as each file
    starts. The file-count bar (unit "it") is ignored. Throttling is the
    caller's.

    `bar` picks how that bar is recognized: "written" by its unit and
    description (a plain tqdm base, untouched by huggingface_hub's disable
    switches), "reconstruct" by its name, RECONSTRUCT_BAR (huggingface_hub's
    tqdm base, which is passed bar names).
    """
    if bar == "written":
        from tqdm.std import tqdm as base
    elif bar == "reconstruct":
        from huggingface_hub.utils import tqdm as base
    else:
        raise ValueError(f"unknown progress bar {bar!r}")

    class ProgressTqdm(base):
        def __init__(self, *args, **kwargs):
            name = kwargs.get("name")
            kwargs["file"] = open(os.devnull, "w")  # noqa: SIM115 (closed in close())
            kwargs["disable"] = False
            super().__init__(*args, **kwargs)
            if bar == "reconstruct":
                self._reports = name == RECONSTRUCT_BAR
            else:
                self._reports = self.unit == "B" and not str(self.desc).startswith("Downloading bytes")

        def update(self, n=1):
            result = super().update(n)
            if self._reports:
                on_progress(int(self.n), int(self.total or 0))
            return result

        def close(self):
            sink = self.fp
            super().close()
            if sink is not None and not sink.closed:
                sink.close()

    # tqdm's default lock includes a multiprocessing RLock whose semaphore
    # leaks when an AppKit app quits (no Python finalization); downloads only
    # use threads.
    ProgressTqdm.set_lock(threading.RLock())
    return ProgressTqdm


def resolve_model_path(
    model_repo: str,
    on_download: Callable[[], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Resolve (downloading into the hub cache if needed) the local folder for a model repo.

    `on_download` is called just before a download starts, so callers can
    announce it. `on_progress(done_bytes, total_bytes)` is called from the
    download threads as bytes are written.
    """
    found = local_model_path(model_repo)
    if found is not None:
        return found
    if on_download is not None:
        on_download()
    from huggingface_hub import snapshot_download

    kwargs = {"tqdm_class": progress_tqdm(on_progress, bar="written")} if on_progress is not None else {}
    return Path(snapshot_download(repo_id=model_repo, cache_dir=str(cache_dir()[0]), **kwargs))
