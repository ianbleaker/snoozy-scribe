"""Small process, disk and memory helpers.

Stdlib only: bootstrap.py imports this before the runtime (yaml, MLX, ...) is
on sys.path.
"""

from __future__ import annotations

import ctypes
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


class _RusageInfoV2(ctypes.Structure):
    """`struct rusage_info_v2` from <sys/resource.h>."""

    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups",
            "ri_pageins", "ri_wired_size", "ri_resident_size", "ri_phys_footprint",
            "ri_proc_start_abstime", "ri_proc_exit_abstime", "ri_child_user_time",
            "ri_child_system_time", "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups",
            "ri_child_pageins", "ri_child_elapsed_abstime", "ri_diskio_bytesread",
            "ri_diskio_byteswritten",
        )  # fmt: skip
    ]


_RUSAGE_INFO_V2 = 2


@functools.cache
def _libproc() -> ctypes.CDLL:
    return ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)


def phys_footprint(pid: int) -> int | None:
    """`pid`'s physical footprint in bytes (Activity Monitor's Memory column,
    which unlike RSS counts Metal and unified-memory buffers), or None when
    it can't be read (no such process, not ours, no libproc)."""
    try:
        info = _RusageInfoV2()
        if _libproc().proc_pid_rusage(int(pid), _RUSAGE_INFO_V2, ctypes.byref(info)) != 0:
            return None
        return int(info.ri_phys_footprint)
    except (OSError, AttributeError, ValueError, OverflowError):
        return None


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
