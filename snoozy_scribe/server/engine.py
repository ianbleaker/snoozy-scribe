"""One `mlx_vlm.server` child serving one model (#165): started on demand,
stopped by the pool (pool.py) when idle or evicted.

A child rather than in-process: killing it is the only reliable way to hand
back the 15-20 GB of unified memory its models take, it keeps MLX off every
thread but the app's dictation worker, and an engine crash can't take
dictation down. It always binds 127.0.0.1 (mlx_vlm.server defaults to
0.0.0.0) on a free port only the gateway knows.

Its output appends to "<APP_NAME> engine.log" beside the app log.

mlx_vlm loads a model lazily, inside the first request that names it. The
engine remembers whether its model is loaded, so the gateway can tell when
a request will load it and report it through `on_model_loading(role,
started)` (the pool turns that into the app's toast).
"""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import sys
import io
import threading
import time
import urllib.request
import wave
from collections.abc import Callable
from pathlib import Path

from snoozy_scribe import identity, paths
from snoozy_scribe.server import models
from snoozy_scribe.sysutil import phys_footprint, stop_process

log = logging.getLogger(__name__)

LOG_PATH = identity.LOG_PATH.with_name(f"{identity.APP_NAME} engine.log")
HEALTH_INTERVAL = 0.5
STOP_GRACE_SECONDS = 5.0
# A warm-up request may wait on a big model's load.
WARMUP_TIMEOUT = 600.0
# mlx_vlm's automatic prefix cache (APC), in memory only, so an agent's next
# turn reuses the prompt it already read. Hybrid and sliding-window models
# (Qwen3.6, Qwen4, gemma 4) can only resume from a whole-prompt snapshot.
# mlx_vlm takes one just before the prompt's last guard token(s), plus one
# every 2048 tokens. With one guard token the end snapshot covers the
# "assistant, answer now" tokens the next turn replaces with the reply, so it
# never matched and only the 2048-aligned one did. Eight guard tokens put it
# before them. Four snapshots instead of two leave room for a second client.
# A variable already set in the environment wins.
APC_ENV = {
    "APC_ENABLED": "1",
    "APC_DISK_ENABLED": "0",
    "APC_CHECKPOINT_GUARD_TOKENS": "8",
    "APC_CHECKPOINT_ENTRIES": "4",
}


def engine_env(model: str, slots: int) -> dict:
    """The environment of `model`'s engine child."""
    env = dict(os.environ)
    env["HF_HUB_CACHE"] = str(models.cache_dir()[0])
    # The engine loads only what is already cached: a client request
    # must never trigger a multi-GB download.
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    for name, value in APC_ENV.items():
        env.setdefault(name, value)
    # mlx_vlm's non-distributed server batches every request it gets;
    # the pool's slots only mean something if the child takes no more.
    env.setdefault("MLX_VLM_MAX_NUM_SEQS", str(slots))
    # A drafter applies to every model the child loads, so it's set per
    # model (#193), never inherited: one set in a shell would otherwise
    # land on Whisper and TTS engines too.
    for name in [name for name in env if name.startswith("MLX_VLM_DRAFT_")]:
        del env[name]
    drafter = models.active_drafter(model)
    if drafter is not None:
        env["MLX_VLM_DRAFT_MODEL"] = drafter
    return env


class EngineStartError(Exception):
    def __init__(self, message: str, log_path: Path = LOG_PATH) -> None:
        super().__init__(message)
        self.message = message
        self.log_path = log_path


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _healthy(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=2) as response:
            return response.status == 200
    except OSError:
        return False


def is_engine_process(pid: int) -> bool:
    """True when `pid` is alive and its command line runs mlx_vlm.server."""
    result = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True)
    return result.returncode == 0 and "mlx_vlm.server" in result.stdout


def kill_stale(pid: int) -> bool:
    """Kill an engine left behind by a crashed app. Returns True if one was killed."""
    if not is_engine_process(pid):
        return False
    log.info("model server: killing stale engine pid %d", pid)
    try:
        os.kill(pid, 15)
        for _ in range(int(STOP_GRACE_SECONDS / 0.1)):
            time.sleep(0.1)
            if not is_engine_process(pid):
                return True
        os.kill(pid, 9)
    except ProcessLookupError:
        pass
    return True


def silent_wav(seconds: float = 0.5) -> bytes:
    """A silent 16 kHz mono 16-bit WAV, for an STT warm-up."""
    frames = int(16000 * seconds)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"\0\0" * frames)
    return buffer.getvalue()


def warmup_request(role: str, repo: str, voices: list[str], messages: list[dict] | None = None) -> dict:
    """The minimal request that loads `repo` for `role` (a pinned model):
    `method`, `path` and either `json` or `data` plus `files`. Scribe's own
    owners warm like their role: cleanup (#196) like chat, dictation STT
    (#204) like stt. `messages` replace chat's "hi", so the engine caches
    their prefix (#201)."""
    # Lazy: pool imports this module.
    from snoozy_scribe.server.pool import SCRIBE_CLEANUP, SCRIBE_STT

    if role in ("chat", SCRIBE_CLEANUP):
        body = {"model": repo, "messages": messages or [{"role": "user", "content": "hi"}], "max_tokens": 1}
        return {"method": "POST", "path": "/v1/chat/completions", "json": body}
    if role in ("stt", SCRIBE_STT):
        return {
            "method": "POST",
            "path": "/v1/audio/transcriptions",
            "data": {"model": repo},
            "files": {"file": ("silence.wav", silent_wav(), "audio/wav")},
        }
    if role == "tts":
        body = {"model": repo, "input": "Hi"}
        if voices:
            body["voice"] = voices[0]
        return {"method": "POST", "path": "/v1/audio/speech", "json": body}
    raise ValueError(f"unknown role {role!r}")


class Engine:
    """One mlx_vlm.server child for one `model`. Thread-safe; on_change(state)
    and on_model_loading(role, started) fire from any thread. on_busy(busy)
    fires when `busy` flips, with the engine's lock held so the flips arrive
    in order: it must not block or take another lock that could wait on
    this engine."""

    def __init__(
        self,
        model: str,
        on_change: Callable[[str], None] | None = None,
        on_model_loading: Callable[[str, bool], None] | None = None,
    ) -> None:
        self.model = model
        self.on_change = on_change
        self.on_model_loading = on_model_loading
        self.on_busy: Callable[[bool], None] | None = None
        self._start_lock = threading.Lock()
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._base_url: str | None = None
        self._state = "stopped"
        self._last_used = time.monotonic()
        # Requests routed here and not yet ended (queued or in flight), and
        # per role the requests waiting on this model's load. Guarded by _lock.
        self._requests = 0
        self._loaded = False
        self._loading: dict[str, int] = {}
        # `busy` as last reported to on_busy. Guarded by _lock.
        self._was_busy = False

    # -- state -----------------------------------------------------------

    @property
    def state(self) -> str:
        return self._state

    @property
    def running(self) -> bool:
        return self._state == "running"

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def loading(self) -> bool:
        with self._lock:
            return bool(self._loading)

    @property
    def pid(self) -> int | None:
        proc = self._proc
        return proc.pid if proc is not None and proc.poll() is None else None

    @property
    def busy(self) -> bool:
        """A request queued or in flight, a load in progress, or starting."""
        with self._lock:
            return self._busy_locked()

    def _busy_locked(self) -> bool:
        return self._requests > 0 or bool(self._loading) or self._state == "starting"

    def _report_busy(self) -> None:
        with self._lock:
            busy = self._busy_locked()
            if busy == self._was_busy:
                return
            self._was_busy = busy
            if self.on_busy is not None:
                try:
                    self.on_busy(busy)
                except Exception:
                    log.exception("model server: on_busy failed")

    @property
    def last_used(self) -> float:
        """When the last request began or ended (time.monotonic)."""
        return self._last_used

    def footprint(self) -> int | None:
        """The child's physical footprint in bytes, or None when not running."""
        pid = self.pid
        return phys_footprint(pid) if pid is not None else None

    def _set_state(self, state: str) -> None:
        with self._lock:
            changed = state != self._state
            self._state = state
        self._report_busy()
        if changed and self.on_change is not None:
            try:
                self.on_change(state)
            except Exception:
                log.exception("model server: on_change failed")

    # -- activity --------------------------------------------------------

    def touch(self) -> None:
        """Record activity, postponing the idle unload."""
        self._last_used = time.monotonic()

    def begin_request(self) -> None:
        """A request was routed here; the engine is busy until it ends."""
        with self._lock:
            self._requests += 1
        self._report_busy()
        self.touch()

    def end_request(self) -> None:
        with self._lock:
            self._requests = max(0, self._requests - 1)
        self._report_busy()
        self.touch()

    # -- model loads -----------------------------------------------------

    def begin_model_load(self, role: str) -> bool:
        """A request in `role` is starting. Returns True when it will load
        the model (so the caller must call end_model_load). on_model_loading
        fires per role: its start when the role's first load begins, its end
        when the role's last load ends."""
        with self._lock:
            if self._loaded:
                return False
            first = self._loading.get(role, 0) == 0
            self._loading[role] = self._loading.get(role, 0) + 1
        self._report_busy()
        if first:
            self._notify_loading(role, True)
        return True

    def end_model_load(self, role: str, ok: bool = False) -> None:
        """The request begin_model_load counted got its response (`ok`) or failed."""
        with self._lock:
            if role not in self._loading:
                return
            count = self._loading[role] - 1
            if count > 0:
                self._loading[role] = count
            else:
                del self._loading[role]
            if ok:
                self._loaded = True
            last = count <= 0
        self._report_busy()
        if last:
            self._notify_loading(role, False)

    def _forget_loaded(self) -> None:
        # In-flight loads (_loading) and requests still end themselves.
        with self._lock:
            self._loaded = False

    def _notify_loading(self, role: str, started: bool) -> None:
        if self.on_model_loading is None:
            return
        try:
            self.on_model_loading(role, started)
        except Exception:
            log.exception("model server: on_model_loading failed")

    # -- start -----------------------------------------------------------

    def ensure_running(self, timeout: float = 120) -> str:
        """Start the engine if needed and return its base URL.

        Concurrent callers share one start. Raises EngineStartError when the
        child fails to spawn, exits early or isn't healthy in time.
        """
        with self._start_lock:
            proc = self._proc
            if proc is not None and proc.poll() is None and self._base_url and self._state == "running":
                return self._base_url
            if proc is not None:
                stop_process(proc, STOP_GRACE_SECONDS)
                self._forget_loaded()
            self._set_state("starting")
            try:
                base_url = self._spawn(timeout)
            except BaseException:
                self._set_state("stopped")
                raise
            self.touch()
            self._set_state("running")
            return base_url

    def _spawn(self, timeout: float) -> str:
        from snoozy_scribe.server.pool import ENGINE_SLOTS

        port = _free_port()
        base_url = f"http://127.0.0.1:{port}"
        env = engine_env(self.model, ENGINE_SLOTS)
        drafter = env.get("MLX_VLM_DRAFT_MODEL")
        # Through engine_child, which exits if this process dies without
        # stopping it (crash, force quit).
        argv = [
            sys.executable, "-m", "snoozy_scribe.server.engine_child", str(os.getpid()),
            "mlx_vlm.server", "--host", "127.0.0.1", "--port", str(port),
        ]  # fmt: skip
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        try:
            with LOG_PATH.open("a") as log_file:
                proc = subprocess.Popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                    # So `-m snoozy_scribe...` resolves whatever the app's cwd.
                    cwd=paths.CODE_DIR,
                )
                # Every child appends here; the header tells them apart.
                log_file.write(
                    f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} starting engine for "
                    f"{self.model} (pid {proc.pid}) on port {port}\n"
                )
                log_file.flush()
        except OSError as e:
            raise EngineStartError(f"Couldn't start the model engine: {e}. See {LOG_PATH}.") from e
        log.info(
            "model server: engine pid %d for %s starting on %s%s",
            proc.pid, self.model, base_url, f" (drafter {drafter})" if drafter else "",
        )  # fmt: skip

        deadline = time.monotonic() + timeout
        while True:
            code = proc.poll()
            if code is not None:
                raise EngineStartError(f"The model engine exited with code {code} while starting. See {LOG_PATH}.")
            if _healthy(base_url):
                break
            if time.monotonic() > deadline:
                stop_process(proc, STOP_GRACE_SECONDS)
                raise EngineStartError(f"The model engine didn't start within {int(timeout)} s. See {LOG_PATH}.")
            time.sleep(HEALTH_INTERVAL)

        self._proc = proc
        self._base_url = base_url
        threading.Thread(target=self._watch_exit, args=(proc,), name="engine-exit", daemon=True).start()
        return base_url

    def _watch_exit(self, proc: subprocess.Popen) -> None:
        code = proc.wait()
        if self._proc is not proc:
            return  # stop() already replaced it
        log.warning("model server: engine pid %d (%s) exited unexpectedly (code %s)", proc.pid, self.model, code)
        self._proc = None
        self._base_url = None
        self._forget_loaded()
        self._set_state("stopped")

    # -- warm-up ---------------------------------------------------------

    def warm(self, role: str, messages: list[dict] | None = None) -> bool:
        """Start the engine if needed and load its model for `role` with one
        minimal request (chat `messages`, if given), as a model load (toast).
        Returns whether it loaded; a failure is logged. Raises
        EngineStartError if it can't start."""
        base_url = self.ensure_running()
        if not self.begin_model_load(role):
            return True
        ok = False
        try:
            voices = models.voices(self.model) if role == "tts" else []
            log.info("model server: warming %s (%s)", role, self.model)
            ok = self._send_warmup(base_url, warmup_request(role, self.model, voices, messages))
        except Exception as e:
            log.warning("model server: warming %s (%s) failed: %s", role, self.model, e)
        finally:
            self.end_model_load(role, ok=ok)
        return ok

    def _send_warmup(self, base_url: str, request: dict) -> bool:
        import httpx

        request = dict(request)
        method, path = request.pop("method"), request.pop("path")
        with httpx.Client(timeout=WARMUP_TIMEOUT) as client:
            response = client.request(method, f"{base_url}{path}", **request)
        if response.status_code >= 400:
            log.warning("model server: warm-up %s answered %d: %s", path, response.status_code, response.text[:200])
            return False
        return True

    # -- stop ------------------------------------------------------------

    def stop(self) -> None:
        """Stop the engine (terminate, then kill after 5 s). Safe to call anytime."""
        proc = self._proc
        self._proc = None
        self._base_url = None
        self._forget_loaded()
        if proc is not None:
            stop_process(proc, STOP_GRACE_SECONDS)
            log.info("model server: engine for %s stopped", self.model)
        self._set_state("stopped")

    def shutdown(self) -> None:
        """Stop the engine for good."""
        self.stop()
