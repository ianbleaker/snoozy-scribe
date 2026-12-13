"""The `mlx_vlm.server` child process: started on demand, stopped when idle.

A child rather than in-process: killing it is the only reliable way to hand
back the 15-20 GB of unified memory its models take, it keeps MLX off every
thread but the app's dictation worker, and an engine crash can't take
dictation down. It always binds 127.0.0.1 (mlx_vlm.server defaults to
0.0.0.0) on a free port only the gateway knows.

Its output appends to "<APP_NAME> engine.log" beside the app log.

mlx_vlm loads a model lazily, inside the first request that names it, and
keeps one model per kind (text, speech to text, text to speech). The engine
remembers each role's last-loaded repo for the current child, so the
gateway can tell when a request will load a model and report it through
`on_model_loading(role, started)` (the app shows a toast).
"""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

from snoozy_scribe import identity, paths
from snoozy_scribe.server import models
from snoozy_scribe.sysutil import format_gb, stop_process

log = logging.getLogger(__name__)

LOG_PATH = identity.LOG_PATH.with_name(f"{identity.APP_NAME} engine.log")
HEALTH_INTERVAL = 0.5
# How often the idle watcher checks; the unload lands within this of the timeout.
IDLE_CHECK_SECONDS = 5.0
STOP_GRACE_SECONDS = 5.0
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


class EngineStartError(Exception):
    def __init__(self, message: str, log_path: Path = LOG_PATH) -> None:
        super().__init__(message)
        self.message = message
        self.log_path = log_path


class MemoryGuardError(Exception):
    def __init__(self, total: int, ram: int, repos: list[str]) -> None:
        message = (
            f"The assigned models need {format_gb(total)}, more than {int(models.MEMORY_LIMIT * 100)}% "
            f"of this Mac's {format_gb(ram)} of memory ({', '.join(repos)}). Assign smaller models, "
            "or set server.allow_over_memory: true in config.yaml."
        )
        super().__init__(message)
        self.message = message
        self.total = total
        self.ram = ram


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


def idle_action(
    now: float,
    loaded_roles: set[str],
    last_used: dict[str, float],
    active: dict,
    timeouts: dict[str, float | None],
    engine_last_used: float,
    default_timeout: float | None,
) -> tuple[str, set[str]]:
    """What the idle watcher does now (#164): ("none", set()), ("stop", set())
    or ("restart", roles to keep loaded).

    A loaded role is expired when nothing is in flight for it and it has been
    unused for its timeout (None: never). Nothing expired: none. Every loaded
    role expired: stop. Some: restart keeping the rest. Any request in flight
    on any role (`active`, keyed by role or None for an unknown one) means
    none: a stop or restart would cut it off, including a load not yet
    marked loaded. With no role loaded, the engine stops after
    `default_timeout` without requests.
    """
    if any(count > 0 for count in active.values()):
        return "none", set()
    if not loaded_roles:
        if default_timeout is not None and now - engine_last_used >= default_timeout:
            return "stop", set()
        return "none", set()
    expired = set()
    for role in loaded_roles:
        timeout = timeouts.get(role, default_timeout)
        if timeout is not None and now - last_used.get(role, engine_last_used) >= timeout:
            expired.add(role)
    if not expired:
        return "none", set()
    if expired == loaded_roles:
        return "stop", set()
    return "restart", loaded_roles - expired


class Engine:
    """One mlx_vlm.server child. Thread-safe; on_change(state) and
    on_model_loading(role, started) fire from any thread."""

    def __init__(
        self,
        on_change: Callable[[str], None] | None = None,
        on_model_loading: Callable[[str, bool], None] | None = None,
    ) -> None:
        self.on_change = on_change
        self.on_model_loading = on_model_loading
        self._start_lock = threading.Lock()
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._base_url: str | None = None
        self._state = "stopped"
        self._last_used = time.monotonic()
        self._active = 0
        self._idle_stop = threading.Event()
        self._idle_thread: threading.Thread | None = None
        # role -> repo last loaded by the current child; (role, repo) ->
        # requests waiting on that load. Both guarded by _lock.
        self._loaded: dict[str, str] = {}
        self._loading: dict[tuple[str, str], int] = {}

    # -- state -----------------------------------------------------------

    @property
    def state(self) -> str:
        return self._state

    @property
    def running(self) -> bool:
        return self._state == "running"

    @property
    def pid(self) -> int | None:
        proc = self._proc
        return proc.pid if proc is not None and proc.poll() is None else None

    def _set_state(self, state: str) -> None:
        with self._lock:
            changed = state != self._state
            self._state = state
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
        """A proxied request started; the engine won't idle out until it ends."""
        with self._lock:
            self._active += 1
        self.touch()

    def end_request(self) -> None:
        with self._lock:
            self._active = max(0, self._active - 1)
        self.touch()

    # -- model loads -----------------------------------------------------

    def begin_model_load(self, role: str, repo: str) -> bool:
        """A request for `repo` in `role` is starting. Returns True when it
        will load the model (so the caller must call end_model_load).
        on_model_loading fires per role: its start when the role's first
        load begins, its end when the role's last load ends, whatever the
        repos."""
        with self._lock:
            if self._loaded.get(role) == repo:
                return False
            first = self._role_loads(role) == 0
            key = (role, repo)
            self._loading[key] = self._loading.get(key, 0) + 1
        if first:
            self._notify_loading(role, True)
        return True

    def end_model_load(self, role: str, repo: str, ok: bool) -> None:
        """The request begin_model_load counted got its response (`ok`) or failed."""
        key = (role, repo)
        with self._lock:
            if key not in self._loading:
                return
            count = self._loading[key] - 1
            if count > 0:
                self._loading[key] = count
            else:
                del self._loading[key]
            if ok:
                self._loaded[role] = repo
            last = self._role_loads(role) == 0
        if last:
            self._notify_loading(role, False)

    def _role_loads(self, role: str) -> int:
        """Requests loading any repo for `role`. Caller holds _lock."""
        return sum(count for (r, _repo), count in self._loading.items() if r == role)

    def _forget_loaded(self) -> None:
        # In-flight loads (_loading) still end themselves.
        with self._lock:
            self._loaded.clear()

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

        Concurrent callers share one start. Raises MemoryGuardError before
        spawning when the assigned models won't fit, EngineStartError when
        the child fails to spawn, exits early or isn't healthy in time.
        """
        with self._start_lock:
            proc = self._proc
            if proc is not None and proc.poll() is None and self._base_url and self._state == "running":
                return self._base_url
            if proc is not None:
                stop_process(proc, STOP_GRACE_SECONDS)
                self._forget_loaded()
            self._check_memory()
            self._set_state("starting")
            try:
                base_url = self._spawn(timeout)
            except BaseException:
                self._set_state("stopped")
                raise
            self.touch()
            self._set_state("running")
            self._start_idle_watcher()
            return base_url

    def _check_memory(self) -> None:
        if models.allow_over_memory():
            return
        # A turned-off endpoint's model is never loaded, so it doesn't count.
        roles = [role for role in models.ROLES if models.endpoint_enabled(role)]
        repos = [repo for repo in (models.assigned(role) for role in roles) if repo]
        total, ram, over = models.memory_check(repos)
        if over:
            raise MemoryGuardError(total, ram, repos)

    def _spawn(self, timeout: float) -> str:
        port = _free_port()
        base_url = f"http://127.0.0.1:{port}"
        env = dict(os.environ)
        env["HF_HUB_CACHE"] = str(models.cache_dir()[0])
        # The engine loads only what is already cached: a client request
        # must never trigger a multi-GB download.
        env["HF_HUB_OFFLINE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        for name, value in APC_ENV.items():
            env.setdefault(name, value)
        # Through engine_child, which exits if this process dies without
        # stopping it (crash, force quit).
        argv = [
            sys.executable, "-m", "snoozy_scribe.server.engine_child", str(os.getpid()),
            "mlx_vlm.server", "--host", "127.0.0.1", "--port", str(port),
        ]  # fmt: skip
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        try:
            with LOG_PATH.open("a") as log_file:
                log_file.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} starting engine on port {port}\n")
                log_file.flush()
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
        except OSError as e:
            raise EngineStartError(f"Couldn't start the model engine: {e}. See {LOG_PATH}.") from e
        log.info("model server: engine pid %d starting on %s", proc.pid, base_url)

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
            return  # stop() or a restart already replaced it
        log.warning("model server: engine pid %d exited unexpectedly (code %s)", proc.pid, code)
        self._proc = None
        self._base_url = None
        self._forget_loaded()
        self._set_state("stopped")

    # -- idle unload -----------------------------------------------------

    def _start_idle_watcher(self) -> None:
        if self._idle_thread is not None and self._idle_thread.is_alive():
            return
        self._idle_stop.clear()
        self._idle_thread = threading.Thread(target=self._idle_loop, name="engine-idle", daemon=True)
        self._idle_thread.start()

    def _idle_loop(self) -> None:
        while not self._idle_stop.wait(IDLE_CHECK_SECONDS):
            if self._state != "running":
                continue
            idle_seconds = models.idle_minutes() * 60
            with self._lock:
                busy = self._active > 0
            if not busy and time.monotonic() - self._last_used >= idle_seconds:
                log.info("model server: engine idle for %.0f s, stopping", idle_seconds)
                self.stop()

    # -- stop ------------------------------------------------------------

    def stop(self) -> None:
        """Stop the engine (terminate, then kill after 5 s). Safe to call anytime."""
        proc = self._proc
        self._proc = None
        self._base_url = None
        self._forget_loaded()
        if proc is not None:
            stop_process(proc, STOP_GRACE_SECONDS)
            log.info("model server: engine stopped")
        self._set_state("stopped")

    def shutdown(self) -> None:
        """Stop the engine and the idle watcher for good."""
        self._idle_stop.set()
        self.stop()
