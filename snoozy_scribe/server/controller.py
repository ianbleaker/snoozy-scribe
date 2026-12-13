"""The model server's lifecycle, driven by Settings › Model Server.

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

from snoozy_scribe.listeners import Listeners
from snoozy_scribe.server import models

log = logging.getLogger(__name__)


class ServerController:
    """`notify(text)` reports a start failure to the user. `dictate` is the
    app's dictation hook for /scribe/v1/dictations, passed to the Gateway.
    `on_model_loading(role, started)` is called on the main thread when a
    proxied request starts or finishes loading a model."""

    def __init__(
        self,
        notify: Callable[[str], None],
        dictate: Callable | None = None,
        on_model_loading: Callable[[str, bool], None] | None = None,
    ) -> None:
        self._notify = notify
        self._dictate = dictate
        self._on_model_loading = on_model_loading
        self._gateway = None
        self._listeners = Listeners()
        # Assigned models' size while the engine runs; measured off the main thread.
        self._running_gb: float | None = None

    # --- reading -------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._gateway is not None and self._gateway.running

    @property
    def engine_state(self) -> str:
        """"stopped", "starting" or "running" (always "stopped" while the gateway is off)."""
        return self._gateway.pool.state if self.running else "stopped"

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

    @property
    def lan_access(self) -> bool:
        return models.lan_access()

    def lan_urls(self) -> list[str]:
        """The URLs other devices use, while running with LAN access."""
        return self._gateway.lan_urls if self.running else []

    def api_key(self) -> str | None:
        return models.api_key()

    def lan_pin(self) -> str | None:
        """The HTTPS certificate's key pin, while running with LAN access."""
        return self._gateway.lan_pin if self.running and self._gateway.lan else None

    def add_listener(self, fn: Callable[[], None]) -> None:
        self._listeners.add(fn)

    def remove_listener(self, fn: Callable[[], None]) -> None:
        self._listeners.remove(fn)

    def _changed(self) -> None:
        self._listeners.notify()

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

            on_loading = self._on_model_loading
            self._gateway = Gateway(
                on_change=lambda _state: callAfter(self._engine_changed),
                dictate=self._dictate,
                on_model_loading=(
                    (lambda role, started: callAfter(on_loading, role, started)) if on_loading else None
                ),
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
        models.update_server_state(lambda saved: saved.update(enabled=enabled))
        if enabled:
            self.start()
        else:
            threading.Thread(target=self.stop, name="model-server-stop", daemon=True).start()

    def set_lan_access(self, on: bool) -> None:
        """Persist the choice; a running server restarts to rebind, which
        unloads its models and drops transcription jobs."""
        models.update_server_state(lambda saved: saved.update(lan_access=on))
        if not self.running:
            self._changed()
            return

        def restart() -> None:
            self.stop()
            callAfter(self.start)

        threading.Thread(target=restart, name="model-server-restart", daemon=True).start()

    def regenerate_api_key(self) -> None:
        key = models.regenerate_api_key()
        if self._gateway is not None:
            self._gateway.set_api_key(key)
        self._changed()

    def unload(self) -> None:
        """Stop the engine (freeing its memory); the next request starts it again."""
        if self._gateway is not None:
            threading.Thread(target=self._gateway.pool.stop_unpinned, name="model-server-unload", daemon=True).start()

    def stop_engine(self) -> None:
        """Stop the engine and wait for it. Blocks; run it on a thread."""
        if self._gateway is not None:
            self._gateway.pool.stop_unpinned()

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
