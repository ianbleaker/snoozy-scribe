"""Small process, disk and memory helpers.

Stdlib only: bootstrap.py imports this before the runtime (yaml, MLX, ...) is
on sys.path.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import logging
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

from snoozy_scribe import identity

log = logging.getLogger(__name__)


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
@functools.cache
def ram_bytes() -> int:
    """This Mac's physical memory. Cached: it never changes while running,
    and Settings reads it on every picker refresh (model_catalog)."""
    return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True).stdout)


# Idle-sleep assertions (what `caffeinate -i` does), through IOKit. macOS drops
# an assertion when its process dies, and `pmset -g assertions` lists it under
# our name. Only idle system sleep is held off: the display may still sleep,
# and closing the lid or choosing Sleep still sleeps the Mac.

_IDLE_SLEEP_TYPE = b"PreventUserIdleSystemSleep"
_ASSERTION_LEVEL_ON = 255  # kIOPMAssertionLevelOn
_CF_STRING_ENCODING_UTF8 = 0x08000100  # kCFStringEncodingUTF8


@functools.cache
def _iokit() -> tuple[ctypes.CDLL, ctypes.CDLL]:
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    cf.CFStringCreateWithCString.restype = ctypes.c_void_p
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    cf.CFRelease.restype = None
    iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
    iokit.IOPMAssertionCreateWithName.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
    ]
    iokit.IOPMAssertionCreateWithName.restype = ctypes.c_int
    iokit.IOPMAssertionRelease.argtypes = [ctypes.c_uint32]
    iokit.IOPMAssertionRelease.restype = ctypes.c_int
    return cf, iokit


def assert_no_idle_sleep(name: str) -> int | None:
    """Hold off idle system sleep under `name`; returns the assertion id to
    pass to release_assertion(), or None (logged) when it can't be created."""
    try:
        cf, iokit = _iokit()
        type_ref = cf.CFStringCreateWithCString(None, _IDLE_SLEEP_TYPE, _CF_STRING_ENCODING_UTF8)
        name_ref = cf.CFStringCreateWithCString(None, name.encode(), _CF_STRING_ENCODING_UTF8)
        if not type_ref or not name_ref:
            for ref in (type_ref, name_ref):
                if ref:
                    cf.CFRelease(ref)
            log.warning("couldn't keep the Mac awake: CFString creation failed")
            return None
        assertion_id = ctypes.c_uint32(0)
        try:
            result = iokit.IOPMAssertionCreateWithName(
                type_ref, _ASSERTION_LEVEL_ON, name_ref, ctypes.byref(assertion_id)
            )
        finally:
            cf.CFRelease(type_ref)
            cf.CFRelease(name_ref)
    except (OSError, AttributeError) as e:
        log.warning("couldn't keep the Mac awake: %s", e)
        return None
    if result != 0:
        log.warning("couldn't keep the Mac awake: IOPMAssertionCreateWithName returned %#x", result & 0xFFFFFFFF)
        return None
    return assertion_id.value


def release_assertion(assertion_id: int) -> None:
    """Release an assertion from assert_no_idle_sleep(); failures are logged."""
    try:
        _cf, iokit = _iokit()
        result = iokit.IOPMAssertionRelease(assertion_id)
    except (OSError, AttributeError) as e:
        log.warning("couldn't release the keep-awake assertion: %s", e)
        return
    if result != 0:
        log.warning("couldn't release the keep-awake assertion: IOPMAssertionRelease returned %#x", result & 0xFFFFFFFF)


@contextlib.contextmanager
def prevent_idle_sleep(reason: str) -> Iterator[None]:
    """Keep the Mac from idle-sleeping inside the block, named
    "<app>: <reason>". Never raises if the assertion can't be made."""
    assertion_id = assert_no_idle_sleep(f"{identity.APP_NAME}: {reason}")
    try:
        yield
    finally:
        if assertion_id is not None:
            release_assertion(assertion_id)
