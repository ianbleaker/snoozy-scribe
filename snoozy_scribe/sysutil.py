"""Small process, disk and memory helpers.

Stdlib only: bootstrap.py imports this before the runtime (yaml, MLX, ...) is
on sys.path.
"""

from __future__ import annotations

import functools
import os
import subprocess
from pathlib import Path


def pid_alive(pid: int) -> bool:
    """Whether a process with this pid exists (owned by anyone)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def stop_process(proc: subprocess.Popen, grace: float) -> None:
    """Terminate `proc`, wait `grace` seconds, then kill and wait. A no-op
    if it has already exited."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(grace)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def folder_bytes(folder: Path, *, follow_symlinks: bool = False) -> int:
    """Bytes of the files under `folder`, recursively; 0 if it isn't a folder.
    Symlinks are skipped unless `follow_symlinks`. Unreadable files count 0."""
    folder = Path(folder)
    if not folder.is_dir():
        return 0
    total = 0
    for f in folder.rglob("*"):
        try:
            if f.is_symlink() and not follow_symlinks:
                continue
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            pass
    return total


def format_gb(n: int) -> str:
    """`n` bytes as GB text, in 1024³ units like the RAM figures."""
    return f"{n / 1024**3:.1f} GB"


@functools.cache
def ram_bytes() -> int:
    """This Mac's physical memory."""
    return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True).stdout)
