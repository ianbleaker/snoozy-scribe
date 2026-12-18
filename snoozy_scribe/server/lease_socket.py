"""Lending the app's engines to Scribe's own command-line tools (#238).

The app runs a Unix socket, `engine.sock` in the data folder, from launch to
quit, whether or not Sharing is on. A tool such as `clean_transcript.py`
connects, asks for a model, and gets back the `base_url` of an engine in the
app's pool. It then posts to that engine itself, as `LocalLLM` does with any
lease. One connection holds one lease: the lease is released when the client
sends `release` or the connection closes, so a crashed tool frees its slot.
So a CLI run while the app is open shares the app's loaded model instead of
loading a second copy.

The socket file is mode 0600 in the user's own folder, so the trust boundary
is the same user and there is no API key. It is internal to Scribe's tools,
not a client API.

Protocol v1, newline-delimited JSON (one UTF-8 object per line):

- client: `{"v": 1, "op": "acquire", "model": "<repo id or local path>"}`
- server, one reply: `{"ok": true, "base_url": "http://127.0.0.1:<port>"}`,
  or `{"ok": false, "kind": "pool" | "engine_start" | "bad_request",
  "message": "..."}` and then the server closes the connection.
- after a success, client: `{"op": "load_done", "ok": true|false}` once, then
  `{"op": "release"}`. EOF counts as release; unknown ops are ignored.

The app always routes at `CLIENT` priority with no role: a live dictation's
cleanup goes first, and a load the tool starts shows no app toast. Nothing in
the request can change that.

Imports only the standard library and `paths` at module level; the pool is
imported inside functions, and the gateway never (FastAPI stays out of the
CLI and the app's launch path).
"""

from __future__ import annotations

import json
import logging
import os
import socket
import stat
import threading
from collections.abc import Callable
from pathlib import Path

from snoozy_scribe import paths

SOCKET_PATH = paths.DATA_DIR / "engine.sock"
PROTOCOL_VERSION = 1
# The longest first line the server reads.
MAX_LINE = 64 * 1024
MAX_MODEL_CHARS = 1024

log = logging.getLogger(__name__)


def _send(sock: socket.socket, message: dict) -> None:
    sock.sendall(json.dumps(message).encode() + b"\n")


def _parse_acquire(line: bytes) -> str | None:
    """The model a first line asks for, or None if it isn't a valid v1 acquire."""
    if not line.endswith(b"\n"):
        return None
    try:
        message = json.loads(line)
    except ValueError:
        return None
    if not isinstance(message, dict):
        return None
    if message.get("v") != PROTOCOL_VERSION or message.get("op") != "acquire":
        return None
    model = message.get("model")
    if not isinstance(model, str) or not model or len(model) > MAX_MODEL_CHARS:
        return None
    return model


# --- server (in the app) ---------------------------------------------------


class LeaseServer:
    """Serves leases on `pool` (the app's Pool) at `path`. start() and
    stop() from any thread; each connection runs on its own daemon thread."""

    def __init__(self, pool, path: Path = SOCKET_PATH) -> None:
        self.pool = pool
        self.path = Path(path)
        self._lock = threading.Lock()
        self._listener: socket.socket | None = None
        # (st_dev, st_ino) of the socket file this server bound.
        self._bound: tuple[int, int] | None = None
        self._conns: set[socket.socket] = set()

    def start(self) -> bool:
        """Bind and serve. False if another live server answers on `path`
        (its file is left alone). Raises OSError on a bind failure."""
        path = str(self.path)
        if os.path.lexists(path):
            if _answers(path):
                log.warning("lease socket: another Scribe is serving %s", path)
                return False
            os.unlink(path)
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            listener.bind(path)
            os.chmod(path, 0o600)
            st = os.stat(path)
            listener.listen()
        except OSError:
            listener.close()
            raise
        with self._lock:
            self._listener = listener
            self._bound = (st.st_dev, st.st_ino)
        threading.Thread(target=self._accept, args=(listener,), name="lease-socket", daemon=True).start()
        log.info("lease socket: serving %s", path)
        return True

    def stop(self) -> None:
        """Close the listener and every connection (blocked clients see
        EOF), and remove the socket file if it is still ours. Idempotent."""
        with self._lock:
            listener, self._listener = self._listener, None
            bound, self._bound = self._bound, None
            conns, self._conns = self._conns, set()
        if listener is not None:
            listener.close()
        for conn in conns:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if bound is not None:
            try:
                st = os.stat(self.path)
                if (st.st_dev, st.st_ino) == bound and stat.S_ISSOCK(st.st_mode):
                    os.unlink(self.path)
            except OSError:
                pass

    def _accept(self, listener: socket.socket) -> None:
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return  # closed by stop()
            with self._lock:
                if self._listener is not listener:
                    conn.close()
                    return
                self._conns.add(conn)
            threading.Thread(target=self._serve, args=(conn,), name="lease-socket-conn", daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        try:
            self._handle(conn)
        except Exception:
            # Closing gives the client EOF, so it never waits for a reply.
            log.exception("lease socket: connection failed")
        finally:
            with self._lock:
                self._conns.discard(conn)
            conn.close()

    def _handle(self, conn: socket.socket) -> None:
        from snoozy_scribe.server.pool import CLIENT, EngineStartError, PoolError

        reader = conn.makefile("rb")
        try:
            first = reader.readline(MAX_LINE + 1)
        except OSError:
            return
        if not first.strip():
            return  # a liveness probe, or a client that left
        model = _parse_acquire(first)
        if model is None:
            _send(conn, {"ok": False, "kind": "bad_request", "message": "Not a valid acquire request."})
            return
        try:
            lease = self.pool.route(model, None, CLIENT).wait()
        except EngineStartError as e:
            _send(conn, {"ok": False, "kind": "engine_start", "message": e.message})
            return
        except PoolError as e:
            _send(conn, {"ok": False, "kind": "pool", "message": e.message})
            return
        try:
            _send(conn, {"ok": True, "base_url": lease.base_url})
            for line in reader:
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(message, dict):
                    continue
                op = message.get("op")
                if op == "load_done":
                    lease.load_done(bool(message.get("ok")))
                elif op == "release":
                    break
        except OSError:
            pass
        finally:
            lease.release()


def _answers(path: str) -> bool:
    """Whether a server is listening on the socket at `path`."""
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.connect(path)
    except OSError:
        return False
    finally:
        probe.close()
    return True
