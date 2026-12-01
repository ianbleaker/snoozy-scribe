"""Dev-only smoke test for the model server's engine (not shipped in the app).

Starts the mlx_vlm.server child, prints its URL, then waits for the idle
unload and reports when the engine is gone:

    SNOOZY_SERVER_IDLE_MINUTES=1 .venv/bin/python scripts/server_smoke.py

then check `pgrep -f mlx_vlm.server` is empty. Ctrl-C stops the engine.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from snoozy_scribe.server import models  # noqa: E402
from snoozy_scribe.server.engine import LOG_PATH, Engine  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    engine = Engine(on_change=lambda state: print(f"[{time.strftime('%H:%M:%S')}] engine: {state}", flush=True))
    print(f"engine log: {LOG_PATH}")
    print(f"idle unload after {models.idle_minutes()} min")
    started = time.monotonic()
    try:
        url = engine.ensure_running()
        print(f"engine running at {url} (pid {engine.pid}) after {time.monotonic() - started:.1f} s", flush=True)
        while engine.state != "stopped":
            time.sleep(1)
        print(f"engine stopped after {time.monotonic() - started:.0f} s", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
