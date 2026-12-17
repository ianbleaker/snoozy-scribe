"""Run the model server gateway in the foreground (dev entry point).

    .venv/bin/python -m snoozy_scribe.server

Serves until Ctrl-C, then stops the engines and removes server.json. Runs
whether or not `server.enabled` is set; the app's menu toggle is the user's
switch.
"""

from __future__ import annotations

import logging
import signal
import threading

from snoozy_scribe import activity, keep_awake, migrations, paths
from snoozy_scribe.config import setting
from snoozy_scribe.server.gateway import DISCOVERY_PATH, Gateway
from snoozy_scribe.server.pool import Pool
from snoozy_scribe.settings_store import effective_config_or_empty


def main() -> None:
    from snoozy_scribe.tls import use_system_trust_store

    use_system_trust_store()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    paths.ensure_user_dirs()
    migrations.run()
    gateway: Gateway | None = None

    def engines_changed(state: str) -> None:
        logging.info("engine: %s", state)
        if gateway is not None:
            gateway.engines_changed()

    # The app's ServerController owns its pool the same way (#196).
    pool = Pool(on_change=engines_changed)
    gateway = Gateway(pool)
    done = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    # Explicitly, since a process started in the background inherits SIGINT
    # as ignored and Python then never raises KeyboardInterrupt.
    signal.signal(signal.SIGINT, lambda *_: done.set())
    # Read once: a change to keep_awake applies at the next start.
    keeper = keep_awake.KeepAwake(
        [activity.MODELS, keep_awake.AWAKE],
        "serving models",
        enabled=bool(setting(effective_config_or_empty(), "keep_awake")),
    )
    keeper.attach()
    url = gateway.start()
    print(f"model server at {url} (discovery file {DISCOVERY_PATH}); Ctrl-C to stop", flush=True)
    if gateway.lan_urls:
        print(f"other devices: {', '.join(gateway.lan_urls)} (pin {gateway.lan_pin})", flush=True)
    try:
        while not done.wait(0.5):
            pass
    finally:
        gateway.stop()
        pool.shutdown()
        keeper.detach()


if __name__ == "__main__":
    main()
