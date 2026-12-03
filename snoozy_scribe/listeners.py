"""A list of no-argument change callbacks."""

from __future__ import annotations

from collections.abc import Callable


class Listeners:
    """Callbacks run by notify(), on the caller's thread."""

    def __init__(self) -> None:
        self._fns: list[Callable[[], None]] = []

    def add(self, fn: Callable[[], None]) -> None:
        self._fns.append(fn)

    def remove(self, fn: Callable[[], None]) -> None:
        """Remove `fn`; a no-op if it isn't registered."""
        if fn in self._fns:
            self._fns.remove(fn)

    def notify(self) -> None:
        # A copy, so a listener may remove itself (or add one) while running.
        for fn in list(self._fns):
            fn()
