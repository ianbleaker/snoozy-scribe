"""server.json, the file clients read to find the gateway, and cleanup after
a run that died without removing it.

Standard library plus engine.py only, so the app can clean up at launch
without importing the gateway's web stack.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import subprocess

from snoozy_scribe import paths
from snoozy_scribe.server.engine import kill_stale
from snoozy_scribe.sysutil import pid_alive

log = logging.getLogger(__name__)

DISCOVERY_PATH = paths.USER_DIR / "server.json"
DISCOVERY_VERSION = 1


def write(
    url: str,
    engine_pids: list[int],
    api_key: str | None = None,
    lan_urls: list[str] | None = None,
    lan_pin: str | None = None,
) -> None:
    """Atomically (re)write server.json: clients may read it at any moment.

    `api_key`, `lan_urls` and `lan_pin` (the HTTPS certificate's key pin,
    #133) are written only while LAN access is on. The file is 0600, since
    it can hold the key. `engine_pids` are every running engine child's
    (#165), oldest first; `engine_pid` keeps the oldest (or null) for
    clients that read only that.
    """
    info = {
        "version": DISCOVERY_VERSION,
        "url": url,
        "pid": os.getpid(),
        "engine_pid": engine_pids[0] if engine_pids else None,
        "engine_pids": list(engine_pids),
    }
    if api_key is not None:
        info["api_key"] = api_key
    if lan_urls is not None:
        info["lan_urls"] = lan_urls
    if lan_pin is not None:
        info["lan_pin"] = lan_pin
    DISCOVERY_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = DISCOVERY_PATH.with_name(f".{DISCOVERY_PATH.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(info, indent=2) + "\n")
    os.chmod(tmp, 0o600)
    tmp.replace(DISCOVERY_PATH)


def lan_hosts() -> tuple[list[str], list[str]]:
    """This Mac's names and addresses on the network: its .local name (stable
    across DHCP changes) and its primary IPv4 address, since not every client
    resolves .local. Either is left out when it can't be found."""
    names, ips = [], []
    try:
        name = subprocess.run(
            ["scutil", "--get", "LocalHostName"], capture_output=True, text=True, timeout=2
        ).stdout.strip()
        if name:
            names.append(f"{name}.local")
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        # connect() on UDP sends nothing; it only picks the outgoing interface.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("192.0.2.1", 9))
            address = sock.getsockname()[0]
        if not address.startswith("127."):
            ips.append(address)
    except OSError:
        pass
    return names, ips


def lan_urls(port: int, hosts: tuple[list[str], list[str]]) -> list[str]:
    """The HTTPS URLs another device uses, .local name first."""
    names, ips = hosts
    return [f"https://{host}:{port}" for host in (*names, *ips)]


def remove() -> None:
    try:
        DISCOVERY_PATH.unlink()
    except FileNotFoundError:
        pass


def clear_stale() -> None:
    """Undo a run that died without stopping its server.

    Acts only when the app that wrote server.json is gone: then its engines
    (`engine_pids`, else `engine_pid`; each only if still alive and really
    an mlx_vlm.server) are killed and the file removed. A file written by a live app, such as the other build (dev and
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
        if isinstance(owner, int) and owner != os.getpid() and pid_alive(owner):
            return
        pids = info.get("engine_pids")
        if not isinstance(pids, list):
            pids = [info.get("engine_pid")]
        for pid in pids:
            if isinstance(pid, int) and not isinstance(pid, bool):
                kill_stale(pid)
    log.info("model server: removing stale %s", DISCOVERY_PATH)
    remove()
