"""The model server's lifecycle, shared by the menu and Settings › Models.

Owns the Gateway (created on first start, so its web stack isn't imported
for users who never turn the server on). Main thread only, except `stop()`,
which blocks on the engine child and is run on a thread by callers.
Listeners are called on the main thread after any change.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from PyObjCTools.AppHelper import callAfter

from snoozy_scribe.dictation.state import update_state
from snoozy_scribe.server import models

log = logging.getLogger(__name__)


class ServerController:
    """`notify(text)` reports a start failure to the user. `dictate` is the
    app's dictation hook for /scribe/v1/dictations, passed to the Gateway."""

    def __init__(self, notify: Callable[[str], None], dictate: Callable | None = None) -> None:
        self._notify = notify
        self._dictate = dictate
        self._gateway = None
        self._listeners: list[Callable[[], None]] = []
        # Assigned models' size while the engine runs; measured off the main thread.
        self._running_gb: float | None = None

    # --- reading -------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._gateway is not None and self._gateway.running

    @property
    def engine_state(self) -> str:
        """"stopped", "starting" or "running" (always "stopped" while the gateway is off)."""
        return self._gateway.engine.state if self.running else "stopped"

    def status_label(self) -> str:
        """The state word: off, idle, loading… or running ≈N GB."""
        if not self.running:
            return "off"
        state = self.engine_state
        if state == "starting":
            return "loading…"
        if state == "running":
            return f"running ≈{self._running_gb:.0f} GB" if self._running_gb is not None else "running"
        return "idle"

    def add_listener(self, fn: Callable[[], None]) -> None:
        self._listeners.append(fn)

    def remove_listener(self, fn: Callable[[], None]) -> None:
        if fn in self._listeners:
            self._listeners.remove(fn)

    def _changed(self) -> None:
        for fn in list(self._listeners):
            fn()

    # --- changing ------------------------------------------------------------

    def launch(self) -> None:
        """At app launch: start if enabled, else clear a crashed run's leftovers."""
        if models.enabled():
            self.start()  # the gateway clears stale leftovers first
        else:
            from snoozy_scribe.server import discovery

            discovery.clear_stale()
        self._changed()

    def start(self) -> None:
        if self._gateway is None:
            from snoozy_scribe.server.gateway import Gateway

            self._gateway = Gateway(
                on_change=lambda _state: callAfter(self._engine_changed), dictate=self._dictate
            )
        try:
            self._gateway.start()
        except OSError as e:
            log.error("model server: couldn't start: %s", e)
            self._notify(f"Couldn't start the model server: {e}")
        self._changed()

    def stop(self) -> None:
        """Stop the gateway and engine, removing server.json. Blocks; any thread."""
        if self._gateway is not None:
            self._gateway.stop()
        callAfter(self._changed)

    def set_enabled(self, enabled: bool) -> None:
        """Persist the choice and start or stop (stopping runs on a thread)."""
        saved = models.server_state()
        saved["enabled"] = enabled
        update_state(server=saved)
        if enabled:
            self.start()
        else:
            threading.Thread(target=self.stop, name="model-server-stop", daemon=True).start()

    def unload(self) -> None:
        """Stop the engine (freeing its memory); the next request starts it again."""
        if self._gateway is not None:
            threading.Thread(target=self._gateway.engine.stop, name="model-server-unload", daemon=True).start()

    def stop_engine(self) -> None:
        """Stop the engine and wait for it. Blocks; run it on a thread."""
        if self._gateway is not None:
            self._gateway.engine.stop()

    def _engine_changed(self) -> None:
        if self.engine_state == "running":
            self._running_gb = None

            def measure() -> None:
                repos = [models.assigned(role) for role in models.ROLES]
                total, _ram, _over = models.memory_check(repos)
                self._running_gb = total / 1024**3
                callAfter(self._changed)

            threading.Thread(target=measure, name="model-server-size", daemon=True).start()
        self._changed()
