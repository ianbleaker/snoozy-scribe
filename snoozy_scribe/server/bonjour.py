"""Advertise the LAN listener over Bonjour (#133) as `_snoozy-scribe._tcp`.

Runs `/usr/bin/dns-sd -R` under a small `sh` wrapper that holds its stdin:
when this process exits, even killed, the pipe closes, the wrapper's `read`
returns and it kills dns-sd, so the advert never outlives the gateway. No
run loop is needed, so the dev server advertises the same way as the app.
"""

from __future__ import annotations

import logging
import subprocess

from snoozy_scribe import identity

log = logging.getLogger(__name__)

SERVICE_TYPE = "_snoozy-scribe._tcp"
DNS_SD = "/usr/bin/dns-sd"
# $0 is the dns-sd path, the rest its arguments. `read` blocks until stdin
# closes; dns-sd's output goes nowhere, since we never read it.
_WRAPPER = 'trap \'kill "$pid" 2>/dev/null\' EXIT; "$0" "$@" >/dev/null 2>&1 & pid=$!; read -r _; exit 0'


def _computer_name() -> str:
    try:
        name = subprocess.run(
            ["scutil", "--get", "ComputerName"], capture_output=True, text=True, timeout=2
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        name = ""
    return name or "this Mac"


class Advertiser:
    """One registration; `start` and `stop` are idempotent."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen | None = None

    def start(self, port: int, txt: dict[str, str]) -> None:
        self.stop()
        # Bonjour instance names are at most 63 bytes.
        name = f"{identity.APP_NAME} on {_computer_name()}".encode()[:63].decode(errors="ignore")
        args = [DNS_SD, "-R", name, SERVICE_TYPE, "local", str(port), *(f"{k}={v}" for k, v in txt.items())]
        try:
            self._proc = subprocess.Popen(
                ["/bin/sh", "-c", _WRAPPER, *args],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as e:
            log.warning("model server: couldn't advertise over Bonjour: %s", e)
            return
        log.info("model server: advertising %r as %s on port %d", name, SERVICE_TYPE, port)

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            proc.stdin.close()  # the wrapper kills dns-sd and exits
            proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
