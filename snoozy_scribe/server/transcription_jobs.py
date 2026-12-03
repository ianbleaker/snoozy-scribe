"""Audio file transcription jobs for `/scribe/v1/transcriptions`.

Each job runs transcribe.py (through transcribe_runner) in its own temp dir:
an upload lands in `input/`, the transcript in `output/`. One job runs at a
time and the rest wait in FIFO order, since two Whisper children at once
would use a lot of memory. A finished job and its dir are kept for an hour
for the client to fetch, then purged lazily on the next call. Thread-safe:
the gateway calls in from its event loop and the runner calls back from its
reader thread.
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from snoozy_scribe import transcribe_runner
from snoozy_scribe.transcribe_runner import TranscribeRun, traceback_from

log = logging.getLogger(__name__)

# Seconds a finished job (and its dir) is kept after it finishes.
RETENTION_SECONDS = 3600


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Job:
    id: str
    dir: Path
    argv: list[str]
    status: str = "queued"  # queued, running, done, failed, cancelled
    progress: dict | None = None
    created: str = field(default_factory=_now)
    finished: str | None = None
    result: dict | None = None
    error: dict | None = None
    run: TranscribeRun | None = None
    output_path: str | None = None
    failed: list = field(default_factory=list)
    # A `done` event arrived; the last `error` event's message, if any.
    done: bool = False
    error_message: str | None = None
    # time.monotonic() at finish, for the retention purge.
    finished_at: float | None = None


class TranscriptionJobs:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._queue: list[str] = []
        self._running: Job | None = None

    # --- client calls --------------------------------------------------------

    def submit(self, input_path: Path, job_dir: Path, options: dict) -> Job:
        """Queue a run of `input_path` in `job_dir`; `options` are build_argv
        keywords (decision 12's subset)."""
        argv = transcribe_runner.build_argv(
            input_path, output_dir=job_dir / "output", keep_zip=True, model=None, **options
        )
        job = Job(id=uuid.uuid4().hex, dir=job_dir, argv=argv)
        with self._lock:
            self._purge()
            self._jobs[job.id] = job
            self._queue.append(job.id)
            log.info("transcription job %s queued: %s", job.id, input_path)
            self._start_next()
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            self._purge()
            return self._jobs.get(job_id)

    def delete(self, job_id: str) -> dict | None:
        """Cancel a queued or running job, or discard a finished one; its dir
        goes either way. Returns the final job dict, or None if unknown."""
        with self._lock:
            self._purge()
            job = self._jobs.pop(job_id, None)
            if job is None:
                return None
            if job.status == "queued":
                self._queue.remove(job.id)
                self._finish(job, "cancelled")
            elif job.status == "running":
                # The exit arrives later on the reader thread; _on_exit keeps
                # "cancelled" and starts the next job.
                self._finish(job, "cancelled")
                job.run.terminate()
            shutil.rmtree(job.dir, ignore_errors=True)
            log.info("transcription job %s deleted (%s)", job.id, job.status)
            return self._to_dict(job)

    def to_dict(self, job: Job) -> dict:
        with self._lock:
            return self._to_dict(job)

    def shutdown(self) -> None:
        """Stop a running job and remove every job's dir. The gateway is
        stopping, so the child is waited for (and killed if slow) rather than
        left to clean up after itself."""
        with self._lock:
            jobs = list(self._jobs.values())
            running = self._running
            for job in jobs:
                if job.status in ("queued", "running"):
                    self._finish(job, "cancelled")
            self._jobs.clear()
            self._queue.clear()
        # Outside the lock: the reader thread takes it to report the exit.
        if running is not None and running.run is not None:
            running.run.stop()
        # A running job that was just deleted is no longer in `jobs`.
        for job_dir in {job.dir for job in jobs} | ({running.dir} if running is not None else set()):
            shutil.rmtree(job_dir, ignore_errors=True)

    # --- internals (lock held) ----------------------------------------------

    def _to_dict(self, job: Job) -> dict:
        out = {
            "id": job.id,
            "status": job.status,
            "progress": job.progress,
            "created": job.created,
            "finished": job.finished,
            "result": job.result,
            "error": job.error,
        }
        if job.status == "queued" and job.id in self._queue:
            out["position"] = self._queue.index(job.id) + 1
        return out

    def _finish(self, job: Job, status: str) -> None:
        job.status = status
        job.finished = _now()
        job.finished_at = time.monotonic()

    def _purge(self) -> None:
        cutoff = time.monotonic() - RETENTION_SECONDS
        for job_id, job in list(self._jobs.items()):
            if job.finished_at is not None and job.finished_at < cutoff and job is not self._running:
                del self._jobs[job_id]
                shutil.rmtree(job.dir, ignore_errors=True)

    def _start_next(self) -> None:
        if self._running is not None or not self._queue:
            return
        job = self._jobs[self._queue.pop(0)]
        job.status = "running"
        job.run = TranscribeRun(
            job.argv,
            on_line=lambda _line: None,
            on_event=lambda event: self._on_event(job, event),
            on_exit=lambda code, tail: self._on_exit(job, code, tail),
        )
        self._running = job
        try:
            job.run.start()
        except OSError as e:
            log.exception("transcription job %s couldn't start", job.id)
            job.error = {"message": f"Couldn't start transcribe.py: {e}", "traceback": None}
            self._finish(job, "failed")
            self._running = None
            self._start_next()
            return
        log.info("transcription job %s running", job.id)

    # --- runner callbacks (reader thread) -----------------------------------

    def _on_event(self, job: Job, event: dict) -> None:
        with self._lock:
            phase = event.get("phase")
            if phase in ("vad", "transcribe"):
                job.progress = {"phase": phase, "pct": event.get("pct"), "track": event.get("track"), "label": None}
            elif phase == "step":
                job.progress = {"phase": "step", "pct": None, "track": None, "label": event.get("label")}
            elif phase == "done":
                job.done = True
                job.output_path = event.get("output_path")
                job.failed = event.get("failed", [])
            elif phase == "error":
                job.error_message = event.get("message")

    def _on_exit(self, job: Job, returncode: int, stderr_tail: list[str]) -> None:
        with self._lock:
            if job.status == "cancelled":
                shutil.rmtree(job.dir, ignore_errors=True)
            elif job.done:
                output_dir = job.dir / "output"
                files = {}
                if output_dir.is_dir():
                    files = {
                        p.name: p.read_text(errors="replace") for p in sorted(output_dir.rglob("*")) if p.is_file()
                    }
                transcript = ""
                if job.output_path and Path(job.output_path).is_file():
                    transcript = Path(job.output_path).read_text(errors="replace")
                job.result = {"transcript": transcript, "files": files, "failed": job.failed}
                self._finish(job, "done")
            else:
                job.error = {
                    "message": job.error_message or f"transcribe.py exited with code {returncode}",
                    "traceback": traceback_from(stderr_tail),
                }
                self._finish(job, "failed")
            log.info("transcription job %s %s", job.id, job.status)
            if self._running is job:
                self._running = None
            self._start_next()
