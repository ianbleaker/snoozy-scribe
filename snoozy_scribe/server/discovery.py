"""server.json, the file clients read to find the gateway, and cleanup after
a run that died without removing it.

Standard library plus engine.py only, so the app can clean up at launch
without importing the gateway's web stack.
"""

from __future__ import annotations

import json
import logging
import os

from snoozy_scribe import paths
from snoozy_scribe.server.engine import kill_stale

log = logging.getLogger(__name__)

DISCOVERY_PATH = paths.USER_DIR / "server.json"
DISCOVERY_VERSION = 1


def write(url: str, engine_pid: int | None) -> None:
    """Atomically (re)write server.json: clients may read it at any moment."""
    info = {"version": DISCOVERY_VERSION, "url": url, "pid": os.getpid(), "engine_pid": engine_pid}
    DISCOVERY_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = DISCOVERY_PATH.with_name(f".{DISCOVERY_PATH.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(info, indent=2) + "\n")
    tmp.replace(DISCOVERY_PATH)


def remove() -> None:
    try:
        DISCOVERY_PATH.unlink()
    except FileNotFoundError:
        pass


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def clear_stale() -> None:
    """Undo a run that died without stopping its server.

    Acts only when the app that wrote server.json is gone: then its engine
    (if still alive and really an mlx_vlm.server) is killed and the file
    removed. A file written by a live app, such as the other build (dev and
    release share Application Support), is left alone.
    """
    try:
        info = json.loads(DISCOVERY_PATH.read_text())
    except FileNotFoundError:
        return
    except (OSError, ValueError):
        info = None
    if isinstance(info, dict):
        owner = info.get("pid")
        if isinstance(owner, int) and owner != os.getpid() and _alive(owner):
            return
        engine_pid = info.get("engine_pid")
        if isinstance(engine_pid, int):
            kill_stale(engine_pid)
    log.info("model server: removing stale %s", DISCOVERY_PATH)
    remove()
