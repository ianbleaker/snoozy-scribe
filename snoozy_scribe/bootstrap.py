"""Release build entry point: set up the libraries and models, then run dictate.py.

The release launcher (snoozy_scribe/launcher/snoozy-scribe.c, RELEASE_BUILD)
runs this file on the bundled Python, with only the stdlib, the app code
(Contents/Resources/app) and the bootstrap's PyObjC
(Contents/Resources/bootstrap) on sys.path. The libraries aren't shipped in
the bundle: on first launch, and whenever an update changes the lock, the
bundled `uv` syncs the hashed lock into
`<Application Support>/data/runtime/<lock sha256>/`.

A plain `--target` folder rather than a venv: a venv's pyvenv.cfg pins the
interpreter's absolute path, which would break when the user moves the app.
The install goes to `<hash>.<pid>.partial/` and is renamed into place only
when it completes, so an interrupted install never becomes the live folder.
The pid in the name keeps a new install apart from a `uv` orphaned by a
killed launch.

When the runtime folder or a dictation model the config needs is missing,
the setup window (snoozy_scribe/setup_window.py) runs the install and the
downloads with progress, saves the auto-update choice, and relaunches the
app; the relaunched app finds everything in place and goes straight to
dictate.py.

Imports are stdlib, PyObjC (AppKit/Foundation, from the bundle's bootstrap
folder) and `snoozy_scribe.paths` (which imports only `identity`, also
stdlib) until the runtime folder is on sys.path.
"""

from __future__ import annotations

import errno
import hashlib
import os
import runpy
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

from snoozy_scribe import paths

APP_DIR = Path(__file__).resolve().parent.parent  # Contents/Resources/app
RESOURCES_DIR = APP_DIR.parent
BOOTSTRAP_DIR = RESOURCES_DIR / "bootstrap"
PYTHON = RESOURCES_DIR / "python" / "bin" / "python3"
UV = RESOURCES_DIR / "uv"
LOCK = APP_DIR / "requirements.runtime.lock"
RUNTIME_ROOT = paths.DATA_DIR / "runtime"
UV_CACHE_DIR = paths.DATA_DIR / "cache" / "uv"
# The runtime folder (~950 MB) plus uv's wheel cache (~1 GB), with headroom.
RUNTIME_SPACE = 2500 * 1000**2

# Sparkle's user-defaults keys; Info.plist turns automatic checks off until
# the user chooses in the setup window.
AUTO_CHECKS_KEY = "SUEnableAutomaticChecks"
AUTO_UPDATE_KEY = "SUAutomaticallyUpdate"

NO_NETWORK = "Couldn't reach the download server. Check your connection, then Retry."
CORRUPTED = "Download was corrupted. Retry to download it again."
_TLS_OR_PROXY = ("certificate", "ssl", "tls", "proxy")
_NETWORK = (
    "connect", "dns", "nodename", "timed out", "timeout", "unreachable",
    "failed to fetch", "error sending request", "connection reset", "network",
)
_CORRUPTED = ("hash mismatch", "consistency check failed", "checksum")
_DISK_FULL = ("no space left", "os error 28", "errno 28")


def log(message: str) -> None:
    # stdout is the app log (the launcher redirects it).
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} bootstrap: {message}", flush=True)


def lock_hash() -> str:
    return hashlib.sha256(LOCK.read_bytes()).hexdigest()


def runtime_dir() -> Path:
    return RUNTIME_ROOT / lock_hash()


def gigabytes(n: int) -> str:
    return f"{n / 1000**3:.1f} GB"


def free_bytes(path: Path) -> int:
    while not path.exists() and path != path.parent:
        path = path.parent
    return shutil.disk_usage(path).free


def disk_full_message(needed: int, free: int) -> str:
    return (
        f"Not enough disk space: setup needs about {gigabytes(needed)} and "
        f"{gigabytes(free)} is free. Free up some space, then Retry."
    )


def failure_message(detail: str, needed: int, where: Path) -> str:
    """The message the setup window shows for a failed step.

    `detail` is the error text (uv's output, or a Python exception chain);
    `needed` is the step's disk need, for the full-disk message.
    """
    lowered = detail.lower()
    if any(k in lowered for k in _DISK_FULL):
        return disk_full_message(needed, free_bytes(where))
    if any(k in lowered for k in _TLS_OR_PROXY):
        return detail.strip()
    if any(k in lowered for k in _CORRUPTED):
        return CORRUPTED
    if any(k in lowered for k in _NETWORK):
        return NO_NETWORK
    return detail.strip()


def exception_text(e: BaseException) -> str:
    """The exception and its causes, one per line, ENOSPC spelled out."""
    lines = []
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, OSError) and e.errno == errno.ENOSPC:
            lines.append("No space left on device")
        lines.append(f"{type(e).__name__}: {e}")
        e = e.__cause__ or e.__context__
    return "\n".join(lines)


def uv_error_text(lines: list[str]) -> str:
    """uv's error and its causes: from the first `error:` line, without hints."""
    start = next((i for i, line in enumerate(lines) if line.startswith("error:")), 0)
    return "\n".join(line for line in lines[start:] if not line.startswith("hint:"))


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _partial_in_use(partial: Path) -> bool:
    """True for another live launch's unfinished install (`<hash>.<pid>.partial`)."""
    pid = partial.name.removesuffix(".partial").rpartition(".")[2]
    return pid.isdigit() and int(pid) != os.getpid() and _pid_alive(int(pid))


def remove_stale_partials(lock: str) -> None:
    """Delete this lock's unfinished installs whose launch is gone."""
    if not RUNTIME_ROOT.is_dir():
        return
    for partial in RUNTIME_ROOT.glob(f"{lock}*.partial"):
        if _partial_in_use(partial):
            continue
        log(f"removing an interrupted install at {partial}")
        shutil.rmtree(partial, ignore_errors=True)


def remove_old_runtimes(current: Path) -> None:
    """After a swap to `current`, delete every other runtime folder (from
    earlier locks) and any unfinished install, except another live
    launch's."""
    for entry in RUNTIME_ROOT.iterdir():
        if entry == current or (entry.name.endswith(".partial") and _partial_in_use(entry)):
            continue
        log(f"removing old runtime folder {entry.name}")
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry, ignore_errors=True)
        else:
            entry.unlink(missing_ok=True)


class Installer:
    """Runs `uv pip sync` for the setup window, and stops it on quit."""

    def __init__(self, target: Path) -> None:
        self.target = target
        self._process: subprocess.Popen | None = None
        self._cancelled = False

    def install(self, progress) -> None:
        """Sync the lock into the target via a partial folder; raise SetupFailed on failure."""
        from snoozy_scribe.setup_window import SetupFailed

        progress.update("Installing components…")
        RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
        remove_stale_partials(self.target.name)
        free = free_bytes(RUNTIME_ROOT)
        if free < RUNTIME_SPACE:
            raise SetupFailed(disk_full_message(RUNTIME_SPACE, free))
        partial = self.target.with_name(f"{self.target.name}.{os.getpid()}.partial")
        env = dict(os.environ, UV_CACHE_DIR=str(UV_CACHE_DIR))
        cmd = [
            str(UV), "pip", "sync",
            "--require-hashes",
            # The keychain's CAs too, for TLS-inspecting proxies (tls.py).
            "--system-certs",
            "--python", str(PYTHON),
            "--target", str(partial),
            "--no-progress",
            str(LOCK),
        ]
        log(f"installing libraries into {self.target}")
        started = time.monotonic()
        tail: deque[str] = deque(maxlen=12)
        # uv prints no progress without a terminal, so the bar stays
        # indeterminate; its output goes to the app log and, on failure,
        # into the message.
        self._process = subprocess.Popen(
            cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True,
        )
        for line in self._process.stdout:
            print(line, end="", flush=True)
            if line.strip():
                tail.append(line.rstrip())
        returncode = self._process.wait()
        self._process = None
        if self._cancelled:
            raise SetupFailed("Setup was cancelled.")
        if returncode != 0:
            shutil.rmtree(partial, ignore_errors=True)
            detail = uv_error_text(list(tail)) or f"uv exited with code {returncode}"
            log(f"uv pip sync failed with exit code {returncode}")
            raise SetupFailed(failure_message(detail, RUNTIME_SPACE, RUNTIME_ROOT))
        os.replace(partial, self.target)
        log(f"libraries installed in {time.monotonic() - started:.0f}s")
        remove_old_runtimes(self.target)

    def cancel(self) -> None:
        self._cancelled = True
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()


def activate_runtime(runtime: Path) -> None:
    """Put the runtime on this process's path and on every child's."""
    if str(runtime) not in sys.path:
        sys.path.insert(0, str(runtime))
    # truststore comes from the runtime folder.
    from snoozy_scribe.tls import use_system_trust_store

    use_system_trust_store()
    # The transcription window runs transcribe.py on the bundled python3 as
    # a child process; it needs the same code, bootstrap and runtime folders.
    os.environ["PYTHONPATH"] = os.pathsep.join(
        str(p) for p in (APP_DIR, BOOTSTRAP_DIR, runtime)
    )
    os.environ["PYTHONNOUSERSITE"] = "1"


def required_models() -> list[str]:
    """The dictation models config.yaml needs.

    Dictation's Whisper model (`dictation.whisper_model`, else `whisper_model`), plus `dictation.cleanup_model` unless
    `dictation.cleanup` is false. Session-transcription models still
    download on first use. Needs the runtime on sys.path (yaml).
    """
    from snoozy_scribe.config import ConfigError
    from snoozy_scribe.settings_store import effective_config
    from snoozy_scribe.local_llm import DEFAULT_CLEANUP_MODEL

    paths.ensure_user_dirs()
    try:
        config = effective_config()
    except ConfigError:
        # dictate.py shows a bad config itself.
        return []
    repos = []
    dictation = config.get("dictation") or {}
    whisper = dictation.get("whisper_model") or config.get("whisper_model")
    if whisper:
        repos.append(whisper)
    if dictation.get("cleanup", True):
        repos.append(dictation.get("cleanup_model", DEFAULT_CLEANUP_MODEL))
    return repos


def missing_models() -> tuple[list[str], Path]:
    """Required repos with no local copy, and the hub cache they download into."""
    from snoozy_scribe import models

    return [r for r in required_models() if models.local_model_path(r) is None], models.cache_dir()[0]


def _bytes_on_disk(folder: Path) -> int:
    """Bytes already downloaded for a repo: its hub-cache blobs, including
    partial ones a resumed download continues from (snapshots only hold
    symlinks to these)."""
    blobs = folder / "blobs"
    if not blobs.is_dir():
        return 0
    return sum(f.stat().st_size for f in blobs.iterdir() if f.is_file())


def download_models(progress) -> None:
    """Download the missing dictation models with byte progress; raise SetupFailed."""
    from snoozy_scribe import models
    from snoozy_scribe.setup_window import SetupFailed

    repos, cache = missing_models()
    if not repos:
        return
    progress.update("Checking speech models…")
    try:
        sizes = {repo: models.download_size(repo) for repo in repos}
    except Exception as e:
        log(f"model size lookup failed: {exception_text(e)}")
        raise SetupFailed(failure_message(exception_text(e), 0, cache)) from e
    present = {repo: _bytes_on_disk(models.repo_folder(repo)) for repo in repos}
    total = sum(sizes.values())
    remaining = max(total - sum(present.values()), 0)
    try:
        models.check_disk_space(remaining, cache)
    except models.NotEnoughDiskSpace as e:
        raise SetupFailed(disk_full_message(e.needed, e.free)) from e

    finished = 0
    for repo in repos:
        base = finished + present[repo]

        def report(done: int, _total: int, base: int = base) -> None:
            so_far = min(base + done, total)
            progress.update(
                f"Downloading speech models ({gigabytes(so_far)} of {gigabytes(total)})",
                so_far / total if total else None,
            )

        report(0, 0)
        log(f"downloading {repo} into {cache}")
        try:
            models.resolve_model_path(repo, on_progress=report)
        except Exception as e:
            log(f"download of {repo} failed: {exception_text(e)}")
            raise SetupFailed(failure_message(exception_text(e), int(remaining * models.DISK_MARGIN), cache)) from e
        finished += sizes[repo]
    log("models downloaded")


def run_setup(runtime: Path) -> None:
    """Show the setup window; it relaunches the app on success."""
    import AppKit
    from PyObjCTools import AppHelper

    from snoozy_scribe import cocoa_ui, identity, setup_window

    app = AppKit.NSApplication.sharedApplication()
    cocoa_ui.set_regular(True)
    cocoa_ui.ensure_main_menu(identity.RELEASE_APP_NAME)
    defaults = AppKit.NSUserDefaults.standardUserDefaults()
    ask_auto_update = defaults.objectForKey_(AUTO_CHECKS_KEY) is None
    installer = Installer(runtime)

    def work(progress) -> None:
        try:
            if not runtime.is_dir():
                installer.install(progress)
            activate_runtime(runtime)
            download_models(progress)
        except Exception as e:
            log(f"setup failed: {e}")
            raise
        progress.update("Starting snoozy-scribe…", 1.0)

    def on_success(auto_update: bool | None) -> None:
        if auto_update is not None:
            defaults.setBool_forKey_(auto_update, AUTO_CHECKS_KEY)
            defaults.setBool_forKey_(auto_update, AUTO_UPDATE_KEY)
            defaults.synchronize()
            log(f"automatic updates {'on' if auto_update else 'off'}")
        log("setup finished; relaunching")
        cocoa_ui.relaunch()

    def on_quit() -> None:
        log("setup window closed; quitting")
        installer.cancel()
        app.terminate_(None)

    window = setup_window.SetupWindow(work, ask_auto_update, on_success, on_quit)
    window.show()
    AppHelper.runEventLoop()


def run_dictate() -> None:
    dictate = APP_DIR / "dictate.py"
    sys.argv = [str(dictate), *sys.argv[1:]]
    runpy.run_path(str(dictate), run_name="__main__")


def main() -> None:
    runtime = runtime_dir()
    if runtime.is_dir():
        activate_runtime(runtime)
        missing, _ = missing_models()
        if not missing:
            run_dictate()
            return
        log(f"missing models: {', '.join(missing)}")
    else:
        log(f"no runtime folder for this lock at {runtime}")
    run_setup(runtime)


if __name__ == "__main__":
    main()
