"""Download a model into the hub cache, in a child process the app can cancel.

Child: `python -m snoozy_scribe.server.download <repo>` prints JSON lines on
stdout: `{"total": N, "done": M}` first (from a dry run), then `{"done": M}`
at most every 0.5 s, then `{"ok": true}`, or `{"error": "<message>"}` with
exit code 1. HF_HUB_CACHE (set by the app) names the cache. Terminating the
child is how a download is cancelled; the partial files resume next time.

App side: `Downloader` runs one child at a time and reports progress to
listeners on the main thread.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable

log = logging.getLogger(__name__)

PROGRESS_SECONDS = 0.5
# The bar counting bytes written to disk; the others (network bytes, file
# count) are ignored.
RECONSTRUCT_BAR = "huggingface_hub.snapshot_download"


def _emit(**fields) -> None:
    sys.stdout.write(json.dumps(fields) + "\n")
    sys.stdout.flush()


def _child(repo: str) -> int:
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import tqdm as hf_tqdm

    cache = os.environ.get("HF_HUB_CACHE")
    try:
        files = snapshot_download(repo, cache_dir=cache, dry_run=True)
        total = sum(f.file_size or 0 for f in files)
        cached = sum(f.file_size or 0 for f in files if f.is_cached)
        _emit(total=total, done=cached)

        class Reporter(hf_tqdm):
            """Reports the reconstruct bar's bytes, on top of what was cached."""

            def __init__(self, *args, name: str | None = None, **kwargs):
                self._report = name == RECONSTRUCT_BAR
                self._last = 0.0
                kwargs["disable"] = False
                kwargs["file"] = open(os.devnull, "w")  # noqa: SIM115
                super().__init__(*args, name=name, **kwargs)

            def update(self, n=1):
                result = super().update(n)
                now = time.monotonic()
                if self._report and now - self._last >= PROGRESS_SECONDS:
                    self._last = now
                    _emit(done=min(total, cached + int(self.n)))
                return result

        snapshot_download(repo, cache_dir=cache, tqdm_class=Reporter)
    except Exception as e:
        _emit(error=str(e) or type(e).__name__)
        return 1
    _emit(done=total)
    _emit(ok=True)
    return 0


class Downloader:
    """One model download at a time, in a child process. Main thread only.

    Listeners are called on the main thread when a download starts, makes
    progress, finishes, fails or is cancelled. `error` holds the last
    failure's message until the next start.
    """

    def __init__(self) -> None:
        self._proc: subprocess.Popen | None = None
        self._cancelled = False
        self._listeners: list[Callable[[], None]] = []
        self.active_repo: str | None = None
        self.done = 0
        self.total = 0
        self.error: str | None = None

    @property
    def progress(self) -> tuple[int, int]:
        return self.done, self.total

    def add_listener(self, fn: Callable[[], None]) -> None:
        self._listeners.append(fn)

    def remove_listener(self, fn: Callable[[], None]) -> None:
        if fn in self._listeners:
            self._listeners.remove(fn)

    def _changed(self) -> None:
        for fn in list(self._listeners):
            fn()

    def start(self, repo: str) -> None:
        from snoozy_scribe.server import models

        if self.active_repo is not None:
            raise RuntimeError(f"already downloading {self.active_repo}")
        env = dict(os.environ)
        env["HF_HUB_CACHE"] = str(models.cache_dir()[0])
        env.pop("HF_HUB_OFFLINE", None)
        env["PYTHONUNBUFFERED"] = "1"
        models.mark_downloading(repo)
        self.active_repo, self.done, self.total, self.error = repo, 0, 0, None
        self._cancelled = False
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "snoozy_scribe.server.download", repo],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                text=True,
                env=env,
            )
        except OSError as e:
            models.unmark_downloading(repo)
            self.active_repo, self.error = None, str(e)
            self._changed()
            return
        log.info("model download: started %s (pid %d)", repo, self._proc.pid)
        threading.Thread(target=self._read, args=(self._proc, repo), name="model-download", daemon=True).start()
        self._changed()

    def cancel(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._cancelled = True
            self._proc.terminate()

    def shutdown(self) -> None:
        """At app quit: stop the child without waiting for listeners."""
        self.cancel()

    def _read(self, proc: subprocess.Popen, repo: str) -> None:
        from PyObjCTools.AppHelper import callAfter

        error = None
        for line in proc.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if "error" in message:
                error = str(message["error"])
            elif "done" in message:
                callAfter(self._progress, repo, int(message["done"]), message.get("total"))
        code = proc.wait()
        if code != 0 and error is None and not self._cancelled:
            error = f"the download stopped (exit code {code})"
        callAfter(self._finished, repo, error)

    def _progress(self, repo: str, done: int, total: int | None) -> None:
        if repo != self.active_repo:
            return
        self.done = done
        if total is not None:
            self.total = int(total)
        self._changed()

    def _finished(self, repo: str, error: str | None) -> None:
        from snoozy_scribe.server import models

        models.unmark_downloading(repo)
        if repo != self.active_repo:
            return
        log.info("model download: %s %s", repo, "cancelled" if self._cancelled else (error or "done"))
        self.active_repo, self._proc = None, None
        self.error = None if self._cancelled else error
        self._changed()


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python -m snoozy_scribe.server.download <repo>", file=sys.stderr)
        return 2
    from snoozy_scribe.tls import use_system_trust_store

    use_system_trust_store()
    # Progress goes to stdout as JSON; keep library logs out of it.
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    return _child(sys.argv[1])


if __name__ == "__main__":
    sys.exit(main())
