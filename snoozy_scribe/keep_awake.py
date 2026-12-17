"""Keep the Mac from idle-sleeping while counted work runs.

`KeepAwake` holds one idle-sleep assertion (sysutil.assert_no_idle_sleep)
while any of its activities is active and the setting is on, and releases it
when the last one goes idle or the setting is turned off. The app and the
standalone server watch `activity.MODELS` (busy engines, transcribe.py
children) and `AWAKE`.

`AWAKE` counts work that should keep the Mac awake without lighting the
menu-bar glyph, which follows `MODELS` alone: today the `/scribe/v1/dictation`
endpoint, whose clip runs through the dictation pipeline and not a pool engine.

Threads and locks: activity listeners run on whichever thread changed the
count, possibly while that caller holds its own (pool) lock, and must not
block. So `_reconcile()` never reads config: `enabled` is cached and changed
only through set_enabled(). Each call takes only this object's lock, compares
the wanted state against what is held and creates or releases at most one
assertion. Notifies from several threads may arrive out of order; reconciling
against the current state, not toggling, keeps the result right.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence

from snoozy_scribe import identity, sysutil
from snoozy_scribe.activity import Activity

AWAKE = Activity()


class KeepAwake:
    def __init__(
        self,
        activities: Sequence[Activity],
        reason: str,
        *,
        enabled: bool,
        create: Callable[[str], int | None] = sysutil.assert_no_idle_sleep,
        release: Callable[[int], None] = sysutil.release_assertion,
    ) -> None:
        self._activities = tuple(activities)
        self._name = f"{identity.APP_NAME}: {reason}"
        self._create = create
        self._release = release
        self._lock = threading.Lock()
        self._enabled = bool(enabled)
        self._held: int | None = None

    @property
    def holding(self) -> bool:
        return self._held is not None

    def attach(self) -> None:
        """Start listening to the activities, and reconcile once."""
        for activity in self._activities:
            activity.add_listener(self._reconcile)
        self._reconcile()

    def detach(self) -> None:
        """Stop listening, and release any assertion held."""
        for activity in self._activities:
            activity.remove_listener(self._reconcile)
        with self._lock:
            self._drop()

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)
        self._reconcile()

    def _reconcile(self) -> None:
        with self._lock:
            want = self._enabled and any(activity.active for activity in self._activities)
            if want and self._held is None:
                # None (failed, already logged): hold nothing; the next notify retries.
                self._held = self._create(self._name)
            elif not want:
                self._drop()

    def _drop(self) -> None:
        if self._held is not None:
            held, self._held = self._held, None
            self._release(held)
