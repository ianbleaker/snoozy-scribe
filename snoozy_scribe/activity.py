"""Work in progress, counted, so the menu bar can show when a model is busy.

`MODELS` counts model work in this process: busy pool engines (a request
queued or in flight, a model loading, an engine starting) and running
transcribe.py children. Listeners hear when the count leaves or returns to
zero, on the thread that changed it; read `active` for the state. begin() and
end() take only this module's lock and listeners must not block, so callers
may hold their own locks.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from snoozy_scribe.listeners import Listeners


class Activity:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count = 0
        self._listeners = Listeners()

    @property
    def active(self) -> bool:
        return self._count > 0

    def add_listener(self, fn: Callable[[], None]) -> None:
        self._listeners.add(fn)

    def remove_listener(self, fn: Callable[[], None]) -> None:
        self._listeners.remove(fn)

    def begin(self) -> None:
        with self._lock:
            self._count += 1
            changed = self._count == 1
        if changed:
            self._listeners.notify()

    def end(self) -> None:
        with self._lock:
            if self._count == 0:
                return
            self._count -= 1
            changed = self._count == 0
        if changed:
            self._listeners.notify()


MODELS = Activity()
