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

from snoozy_scribe.listeners import Listeners

log = logging.getLogger(__name__)

PROGRESS_SECONDS = 0.5


def _emit(**fields) -> None:
    sys.stdout.write(json.dumps(fields) + "\n")
    sys.stdout.flush()


def _child(repo: str) -> int:
    from huggingface_hub import snapshot_download

    from snoozy_scribe.models import _dry_run_files, progress_tqdm

    cache = os.environ.get("HF_HUB_CACHE")
    try:
        files = _dry_run_files(repo, cache)
        total = sum(f.file_size or 0 for f in files)
        cached = sum(f.file_size or 0 for f in files if f.is_cached)
        _emit(total=total, done=cached)
        last = 0.0

        def report(written: int, _bar_total: int) -> None:
            # The written bytes come on top of what was already cached.
            nonlocal last
            now = time.monotonic()
            if now - last >= PROGRESS_SECONDS:
                last = now
                _emit(done=min(total, cached + written))

        snapshot_download(repo, cache_dir=cache, tqdm_class=progress_tqdm(report, bar="reconstruct"))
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
        self._listeners = Listeners()
        self.active_repo: str | None = None
        self.done = 0
        self.total = 0
        self.error: str | None = None

    @property
    def progress(self) -> tuple[int, int]:
        return self.done, self.total

    def add_listener(self, fn: Callable[[], None]) -> None:
        self._listeners.add(fn)

    def remove_listener(self, fn: Callable[[], None]) -> None:
        self._listeners.remove(fn)

    def _changed(self) -> None:
        self._listeners.notify()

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
        # A model with a measured drafter (#193) fetches it next: the server
        # never downloads. Last, since start() refuses while one is active.
        drafter = models.drafter_for(repo)
        if drafter and not self._cancelled and error is None and not models.is_downloaded(drafter):
            self.start(drafter)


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
