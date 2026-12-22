"""Run transcribe.py as a subprocess and stream its progress.

Shared by the Transcribe audio window and the model server's transcription
jobs: builds the argv from the window's subset of options,
starts the child with `--progress-events`, and reports output lines, parsed
`@@PROGRESS@@` events and the exit through callbacks. The callbacks run on a
reader thread; the window hops them onto the main thread itself.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from collections import deque
from collections.abc import Callable
from pathlib import Path

from snoozy_scribe import paths
from snoozy_scribe.activity import MODELS
from snoozy_scribe.sysutil import stop_process

PROGRESS_EVENT_PREFIX = "@@PROGRESS@@ "
# Tail of the child's stderr kept for a failure dump; tqdm redraws land
# there too, so an uncapped buffer would grow for the whole run.
STDERR_TAIL_LINES = 500

_TRACEBACK_HEADER = "Traceback (most recent call last):"


def build_argv(
    input_path: Path | str | None,
    *,
    output_dir: Path | str | None = None,
    separate: bool = False,
    speaker: str | None = None,
    output_name: str | None = None,
    start: str | None = None,
    end: str | None = None,
    shared_mic: str | None = None,
    model: str | None = None,
    timestamps: str | None = None,
    inaudible: str | None = None,
    bleed_markers: str | None = None,
    output_format: str | None = None,
    keep_zip: bool = False,
) -> list[str]:
    """The transcribe.py command line. An input of None lets transcribe.py
    pick the newest zip in input_dir. `shared_mic` is one or more specs
    separated by `;`. `timestamps` is `elapsed`|`clock`, `inaudible` and
    `bleed_markers` are `show`|`hide`; None adds no flag, leaving the config
    default. `output_format` passes through as `--output-format`. Values aren't validated here: transcribe.py reports bad ones
    as an `error` event."""
    argv = [sys.executable, "-u", str(paths.CODE_DIR / "transcribe.py")]
    if input_path is not None:
        argv.append(str(input_path))
    argv.append("--progress-events")
    if output_dir:
        argv += ["--output-dir", str(output_dir)]
    if separate:
        argv.append("--separate")
    if speaker:
        argv += ["--speaker", speaker]
    if output_name:
        argv += ["--output-name", output_name]
    if start:
        argv += ["--start", start]
    if end:
        argv += ["--end", end]
    for spec in (shared_mic or "").split(";"):
        if spec.strip():
            argv += ["--shared-mic", spec.strip()]
    if model:
        argv += ["--model", model]
    if timestamps is not None:
        argv.append(f"--{timestamps}-timestamps")
    if inaudible is not None:
        argv.append(f"--{inaudible}-inaudible")
    if bleed_markers is not None:
        argv.append(f"--{bleed_markers}-bleed-markers")
    if output_format:
        argv += ["--output-format", output_format]
    if keep_zip:
        argv.append("--keep-zip")
    return argv


def traceback_from(stderr_tail: list[str]) -> str | None:
    """The last run's Python traceback, from its stderr tail. The error
    event only carries `Type: message`; the traceback itself is on stderr,
    after any tqdm noise. sys.exit("error: ...") failures have none. The
    header can share a line with an unterminated bar redraw, so it's matched
    mid-line rather than with startswith."""
    for i, line in enumerate(stderr_tail):
        start = line.find(_TRACEBACK_HEADER)
        if start != -1:
            return "\n".join([line[start:], *stderr_tail[i + 1:]]).rstrip()
    return None


class TranscribeRun:
    """One transcribe.py child. Callbacks run on the reader thread, in
    order: `on_line(line)` for plain output, `on_event(dict)` for progress
    events, then `on_exit(returncode, stderr_tail)` after the last line."""

    def __init__(
        self,
        argv: list[str],
        on_line: Callable[[str], None],
        on_event: Callable[[dict], None],
        on_exit: Callable[[int, list[str]], None],
    ) -> None:
        self.argv = argv
        self._on_line = on_line
        self._on_event = on_event
        self._on_exit = on_exit
        self._proc: subprocess.Popen | None = None

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        # stdin=DEVNULL keeps transcribe.py's _CancelWatcher off (it only arms
        # on a TTY stdin); otherwise launching the app from a
        # terminal would put that terminal into cbreak mode. Config paths
        # resolve against the Application Support folder and the input path
        # is absolute, so the cwd doesn't matter.
        self._proc = subprocess.Popen(
            self.argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        # Counted as model work (the menu bar's writing quill) until it exits.
        MODELS.begin()
        threading.Thread(target=self._read_output, args=(self._proc,), daemon=True).start()

    def terminate(self) -> None:
        """Ask the child to stop; transcribe.py turns SIGTERM into a cancel
        and cleans up its temp dirs. The exit still arrives via on_exit."""
        if self.running:
            self._proc.terminate()

    def stop(self, timeout: float = 2.0) -> None:
        """Terminate and wait for the child, killing it if it hasn't exited
        within `timeout` seconds. Blocks; for shutdown, when nothing will be
        left running to receive on_exit."""
        if not self.running:
            return
        stop_process(self._proc, timeout)

    def _read_output(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None and proc.stderr is not None
        # stderr is drained on its own thread so a chatty tqdm can't fill the
        # pipe and stall the child. Text mode splits tqdm's `\r` redraws into
        # separate lines, which the bounded tail then ages out.
        stderr_tail: deque[str] = deque(maxlen=STDERR_TAIL_LINES)
        stderr_reader = threading.Thread(
            target=lambda: stderr_tail.extend(line.rstrip("\n") for line in proc.stderr),
            daemon=True,
        )
        stderr_reader.start()
        try:
            for line in proc.stdout:
                line = line.rstrip("\n")
                if line.startswith(PROGRESS_EVENT_PREFIX):
                    self._on_event(json.loads(line[len(PROGRESS_EVENT_PREFIX):]))
                else:
                    self._on_line(line)
            returncode = proc.wait()
        finally:
            MODELS.end()
        stderr_reader.join()
        self._on_exit(returncode, list(stderr_tail))
