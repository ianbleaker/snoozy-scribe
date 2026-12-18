"""The model server's lifecycle, driven by Settings › Sharing.

Owns the engine pool from app launch to quit (#196: Scribe's own cleanup
engine runs in it whatever the Access setting) and the Gateway, which serves
other apps from that pool (created on first start, so its web stack isn't
imported for users who never open the server), plus the lease socket that
lends the pool's engines to Scribe's own CLI tools (#238). Main thread only, except
`stop()`, `shutdown()`, `engines()` and `stop_model()`, which block (engine
children, disk) and are run on a thread by callers.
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
    request (proxied, or Scribe's own cleanup) starts or finishes loading a
    model."""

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
        from snoozy_scribe.server.pool import Pool

        self.pool = Pool(
            on_change=self._pool_changed,
            on_model_loading=(
                (lambda role, started: callAfter(on_model_loading, role, started)) if on_model_loading else None
            ),
        )
        from snoozy_scribe.server.lease_socket import LeaseServer

        # Lends pool engines to Scribe's own CLI tools (#238), Sharing or not.
        self._lease_server = LeaseServer(self.pool)
        self._listeners = Listeners()
        # The engines as last read off the main thread (engines()).
        self._engines: list[dict] = []

    # --- reading -------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._gateway is not None and self._gateway.running

    @property
    def engine_state(self) -> str:
        """All engines summed up: "stopped", "starting" or "running"."""
        return self.pool.state

    def engines(self) -> list[dict]:
        """The running engines (pool.snapshot rows), whatever the gateway's
        state. Reads each child's memory: call it off the main thread."""
        rows = self.pool.snapshot()
        self._engines = rows
        return rows

    def status_label(self) -> str:
        """The state word: off, idle, loading… or running ≈N GB (the
        engines' memory as last read by engines()). Engines run for Scribe
        while the gateway is off, so they show then too."""
        state = self.engine_state
        if state == "starting":
            return "loading…"
        if state == "running":
            total = sum(row["memory_bytes"] for row in self._engines)
            return f"running ≈{total / 1024**3:.0f} GB" if total else "running"
        return "idle" if self.running else "off"

    def pin_error(self, repo: str) -> str | None:
        """Why `repo`, set to Keep loaded, couldn't be kept loaded for a
        server role, while running."""
        return self._gateway.pin_errors.get(repo) if self.running else None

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
        """At app launch: start the lease socket, then the gateway if
        enabled, else clear a crashed run's leftovers."""
        try:
            self._lease_server.start()
        except OSError as e:
            # The CLI tools fall back to a private engine.
            log.error("lease socket: couldn't start: %s", e)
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
                self.pool,
                on_change=lambda _state: callAfter(self._engine_changed),
                dictate=self._dictate,
            )
        try:
            self._gateway.start()
        except OSError as e:
            log.error("model server: couldn't start: %s", e)
            self._notify(f"Couldn't start the model server: {e}")
        self._changed()

    def stop(self) -> None:
        """Stop the gateway and every engine but Scribe's own, removing
        server.json. Blocks; any thread."""
        if self._gateway is not None:
            self._gateway.stop()
        callAfter(self._changed)

    def shutdown(self) -> None:
        """At app quit: stop the gateway and the lease socket, then every
        engine. Blocks."""
        if self._gateway is not None:
            self._gateway.stop()
        self._lease_server.stop()
        self.pool.shutdown()

    def set_enabled(self, enabled: bool) -> None:
        """Persist the choice and start or stop (stopping runs on a thread)."""
        models.update_server(lambda saved: saved.update(enabled=enabled))
        if enabled:
            self.start()
        else:
            threading.Thread(target=self.stop, name="model-server-stop", daemon=True).start()

    def set_lan_access(self, on: bool) -> None:
        """Persist the choice; a running server restarts to rebind, which
        unloads its models and drops transcription jobs."""
        models.update_server(lambda saved: saved.update(lan_access=on))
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
        """Stop every engine not kept loaded (freeing its memory), on a
        thread; the next request for a model starts its engine again."""
        threading.Thread(target=self.pool.stop_unpinned, name="model-server-unload", daemon=True).start()

    def unload_model(self, model: str) -> None:
        """Stop `model`'s engine, on a thread."""
        threading.Thread(target=self.pool.stop, args=(model,), name="model-server-unload", daemon=True).start()

    def stop_model(self, model: str) -> None:
        """Stop `model`'s engine and wait for it (before deleting the model).
        Blocks; run it on a thread."""
        self.pool.stop(model)

    def replace_model(self, old_model: str | None) -> None:
        """A role moved off `old_model` (or was turned off): stop that
        model's engine and wait for it to exit, then pin per the roles'
        choices, on one thread, so a new pinned model is admitted with the
        old one's memory already free."""
        if not self.running:
            return
        gateway = self._gateway

        def work() -> None:
            # Scribe's own dictation models may still run on it (#196, #204).
            if old_model and old_model not in self.pool.scribe_models().values():
                self.pool.stop(old_model)
            gateway.pin_roles()

        threading.Thread(target=work, name="model-server-replace", daemon=True).start()

    def refresh_pins(self) -> None:
        """Pin or unpin models per their unload setting (#219), on a thread
        (pinning warms the model): the server roles' while running, and
        Scribe's own always."""
        target = self._gateway.pin_roles if self.running else self.pool.refresh_scribe_pins
        threading.Thread(target=target, name="model-pin", daemon=True).start()

    def _pool_changed(self, _state: str) -> None:
        """The pool's on_change (any thread): server.json's pids, then the UI."""
        gateway = self._gateway
        if gateway is not None:
            gateway.engines_changed()
        callAfter(self._engine_changed)

    def _engine_changed(self) -> None:
        def measure() -> None:
            self.engines()
            callAfter(self._changed)

        threading.Thread(target=measure, name="model-server-size", daemon=True).start()
        self._changed()
