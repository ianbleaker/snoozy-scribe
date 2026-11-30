"""Local model directory resolution, download progress and the disk-space check."""

from __future__ import annotations

import os
import shutil
import threading
from collections.abc import Callable
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from tqdm.std import tqdm

# Headroom over the summed repo file sizes for the disk-space check.
DISK_MARGIN = 1.10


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


def download_size(model_repo: str) -> int:
    """Total size in bytes of the repo's files on the Hub."""
    info = HfApi().model_info(model_repo, files_metadata=True)
    return sum(sibling.size or 0 for sibling in info.siblings or ())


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


def _progress_tqdm(on_progress: Callable[[int, int], None]) -> type[tqdm]:
    """A silent tqdm class for snapshot_download's `tqdm_class`.

    snapshot_download creates two byte bars from it: the network transfer bar
    ("Downloading bytes", only fed by Xet downloads) and the bytes-written bar,
    which every file download feeds. Only the bytes-written bar is reported,
    as `on_progress(done_bytes, total_bytes)`; its total grows as each file
    starts. The file-count bar (unit "it") is ignored.
    """

    class ProgressTqdm(tqdm):
        def __init__(self, *args, **kwargs):
            kwargs["file"] = open(os.devnull, "w")  # noqa: SIM115 (closed in close())
            kwargs["disable"] = False
            super().__init__(*args, **kwargs)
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
    model_dir: Path,
    on_download: Callable[[], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Resolve (downloading if needed) the local directory for a model repo.

    `on_download` is called just before a download starts, so callers can
    announce it. `on_progress(done_bytes, total_bytes)` is called from the
    download threads as bytes are written.
    """
    target_dir = model_target_dir(model_repo, model_dir)
    if not model_is_complete(model_repo, model_dir):
        if on_download is not None:
            on_download()
        kwargs = {"tqdm_class": _progress_tqdm(on_progress)} if on_progress is not None else {}
        snapshot_download(repo_id=model_repo, local_dir=str(target_dir), **kwargs)
    return target_dir
