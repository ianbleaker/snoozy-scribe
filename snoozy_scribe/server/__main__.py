"""Run the model server gateway in the foreground (dev entry point).

    .venv/bin/python -m snoozy_scribe.server

Serves until Ctrl-C, then stops the engine and removes server.json. Runs
whether or not `server.enabled` is set; the app's menu toggle is the user's
switch.
"""

from __future__ import annotations

import logging
import signal
import threading

from snoozy_scribe import paths
from snoozy_scribe.server.gateway import DISCOVERY_PATH, Gateway


def main() -> None:
    from snoozy_scribe.tls import use_system_trust_store

    use_system_trust_store()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    paths.ensure_user_dirs()
    gateway = Gateway(on_change=lambda state: logging.info("engine: %s", state))
    done = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    # Explicitly, since a process started in the background inherits SIGINT
    # as ignored and Python then never raises KeyboardInterrupt.
    signal.signal(signal.SIGINT, lambda *_: done.set())
    url = gateway.start()
    print(f"model server at {url} (discovery file {DISCOVERY_PATH}); Ctrl-C to stop", flush=True)
    if gateway.lan_urls:
        print(f"other devices: {', '.join(gateway.lan_urls)} (pin {gateway.lan_pin})", flush=True)
    try:
        while not done.wait(0.5):
            pass
    finally:
        gateway.stop()


if __name__ == "__main__":
    main()
