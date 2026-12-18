"""snoozy_scribe.sysutil: process, disk and size helpers."""

import os
import subprocess
import sys
import time

import pytest

from snoozy_scribe.sysutil import folder_bytes, format_gb, phys_footprint, pid_alive, prevent_idle_sleep, stop_process


def test_format_gb():
    assert format_gb(1024**3) == "1.0 GB"
    assert format_gb(int(2.5 * 1024**3)) == "2.5 GB"


def test_folder_bytes_skips_symlinks(tmp_path):
    (tmp_path / "a").write_bytes(b"x" * 10)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b").write_bytes(b"y" * 5)
    (tmp_path / "link").symlink_to(tmp_path / "a")
    assert folder_bytes(tmp_path) == 15
    assert folder_bytes(tmp_path, follow_symlinks=True) == 25
    assert folder_bytes(tmp_path / "missing") == 0


def test_pid_alive():
    assert pid_alive(os.getpid())
    child = subprocess.Popen(["true"])
    child.wait()
    assert not pid_alive(child.pid)


def test_stop_process_terminates():
    proc = subprocess.Popen(["sleep", "30"])
    stop_process(proc, 0.2)
    assert proc.poll() is not None


def test_stop_process_kills_when_sigterm_ignored():
    proc = subprocess.Popen(
        [sys.executable, "-c", "import signal,sys,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print(flush=True); time.sleep(30)"],
        stdout=subprocess.PIPE,
    )
    proc.stdout.readline()  # the handler is installed
    start = time.monotonic()
    stop_process(proc, 0.2)
    assert proc.poll() is not None
    assert time.monotonic() - start < 1.5


def test_stop_process_exited_is_noop():
    proc = subprocess.Popen(["true"])
    proc.wait()
    stop_process(proc, 0.2)


def test_phys_footprint():
    assert phys_footprint(os.getpid()) > 0
    child = subprocess.Popen(["true"])
    child.wait()
    assert phys_footprint(child.pid) is None


def _assertions() -> str:
    return subprocess.run(["pmset", "-g", "assertions"], capture_output=True, text=True, check=True).stdout


@pytest.mark.skipif(sys.platform != "darwin", reason="IOKit power assertions are macOS-only")
def test_prevent_idle_sleep_holds_and_releases():
    with prevent_idle_sleep("pytest"):
        assert "pytest" in _assertions()
    assert "pytest" not in _assertions()
