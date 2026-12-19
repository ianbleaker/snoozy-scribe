"""The lease socket (#238) with a fake pool and no engine child: what the
server routes, lease release on release and on disconnect, refusals mapped
to the client's exceptions, the private-pool fallback, stale and live socket
files, the file's mode, and bad requests. Every test uses its own short
socket path, never the real SOCKET_PATH."""

from __future__ import annotations

import json
import os
import shutil
import socket
import stat
import tempfile
import time

import pytest

from snoozy_scribe.server.lease_socket import AppPool, AppUnavailable, LeaseServer, SharedPool
from snoozy_scribe.server.pool import CLIENT, SCRIBE, EngineStartError, MemoryNever, PoolError

BASE_URL = "http://127.0.0.1:43210"


class FakeLease:
    base_url = BASE_URL

    def __init__(self):
        self.loads = []
        self.released = 0

    def load_done(self, ok):
        self.loads.append(ok)

    def release(self):
        self.released += 1


class FakePending:
    def __init__(self, outcome):
        self.outcome = outcome

    def wait(self, timeout=120):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


class FakePool:
    """route() records its arguments and hands out `outcome` (a lease, or
    an exception wait() raises); by default a new FakeLease each time."""

    def __init__(self, outcome=None):
        self.outcome = outcome
        self.routed = []
        self.leases = []

    def route(self, model, role, priority, borrowed=False):
        self.routed.append((model, role, priority, borrowed))
        outcome = self.outcome
        if outcome is None:
            outcome = FakeLease()
            self.leases.append(outcome)
        return FakePending(outcome)


class FakePrivatePool:
    def __init__(self):
        self.acquired = []
        self.shut = 0

    def acquire(self, model, role, priority):
        self.acquired.append((model, role, priority))
        return FakeLease()

    def shutdown(self):
        self.shut += 1


def wait_for(check, seconds=2.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.01)
    return check()


@pytest.fixture
def sock_path():
    folder = tempfile.mkdtemp(prefix="ss", dir="/tmp")
    yield folder + "/e.sock"
    shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture
def serve(sock_path):
    servers = []

    def make(pool, path=sock_path):
        server = LeaseServer(pool, path)
        assert server.start()
        servers.append(server)
        return server

    yield make
    for server in servers:
        server.stop()


def raw_request(path, line: bytes):
    """Send `line` and return (reply, rest): the decoded reply and whatever
    followed it before the server closed."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(2)
        sock.connect(path)
        sock.sendall(line)
        data = b""
        while chunk := sock.recv(4096):
            data += chunk
    first, _, rest = data.partition(b"\n")
    return json.loads(first), rest


def test_acquire_lends_the_engine_at_client_priority(sock_path, serve):
    pool = FakePool()
    serve(pool)
    lease = AppPool(sock_path).acquire("org/model", "cleanup", SCRIBE)
    assert lease.base_url == BASE_URL
    # The app decides: no role, CLIENT, borrowed, whatever the client asked for.
    assert pool.routed == [("org/model", None, CLIENT, True)]
    lease.load_done(True)
    lease.release()
    lease.release()
    fake = pool.leases[0]
    assert wait_for(lambda: fake.released == 1)
    assert fake.loads == [True]


def test_a_client_that_disconnects_releases_its_lease(sock_path, serve):
    pool = FakePool()
    serve(pool)
    lease = AppPool(sock_path).acquire("org/model", None, CLIENT)
    lease._sock.close()  # a crashed client: no release line
    assert wait_for(lambda: pool.leases[0].released == 1)


def test_pool_and_engine_refusals_raise_on_the_client(sock_path, serve):
    pool = FakePool(MemoryNever("org/model", need=10, limit=5, holders=[]))
    serve(pool)
    with pytest.raises(PoolError) as caught:
        AppPool(sock_path).acquire("org/model", None, CLIENT)
    assert caught.value.message == pool.outcome.message

    pool.outcome = EngineStartError("The engine failed to start.")
    with pytest.raises(EngineStartError, match="The engine failed to start."):
        AppPool(sock_path).acquire("org/model", None, CLIENT)


def test_no_app_falls_back_to_a_private_pool_for_good(sock_path, serve):
    with pytest.raises(AppUnavailable):
        AppPool(sock_path).acquire("org/model", None, CLIENT)

    private = FakePrivatePool()
    made = []

    def make_private():
        made.append(private)
        return private

    shared = SharedPool(sock_path, make_private=make_private)
    shared.acquire("org/model", "cleanup", SCRIBE)
    app_pool = FakePool()
    serve(app_pool)
    shared.acquire("org/model", "cleanup", SCRIBE)
    assert made == [private]
    assert private.acquired == [("org/model", "cleanup", SCRIBE)] * 2
    assert app_pool.routed == []
    shared.shutdown()
    assert private.shut == 1


def test_shared_pool_uses_the_app_while_it_runs(sock_path, serve):
    app_pool = FakePool()
    serve(app_pool)
    made = []
    shared = SharedPool(sock_path, make_private=lambda: made.append(1))
    lease = shared.acquire("org/model", "cleanup", SCRIBE)
    assert lease.base_url == BASE_URL
    lease.release()
    assert made == []
    shared.shutdown()


def test_a_stale_socket_file_is_replaced_and_a_live_one_kept(sock_path, serve):
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(sock_path)
    stale.close()  # the file stays, nobody listens
    assert os.path.exists(sock_path)
    pool = FakePool()
    serve(pool)

    second = LeaseServer(FakePool(), sock_path)
    assert second.start() is False
    second.stop()
    lease = AppPool(sock_path).acquire("org/model", None, CLIENT)
    assert lease.base_url == BASE_URL and len(pool.routed) == 1
    lease.release()


def test_socket_file_is_private_and_removed_on_stop(sock_path):
    server = LeaseServer(FakePool(), sock_path)
    assert server.start()
    mode = os.stat(sock_path).st_mode
    assert stat.S_ISSOCK(mode) and stat.S_IMODE(mode) == 0o600
    server.stop()
    server.stop()
    assert not os.path.exists(sock_path)


@pytest.mark.parametrize(
    "line",
    [
        b"not json\n",
        b'{"v": 1, "op": "acquire"}\n',
        b'{"v": 2, "op": "acquire", "model": "org/model"}\n',
    ],
)
def test_a_bad_first_line_gets_bad_request_then_close(sock_path, serve, line):
    pool = FakePool()
    serve(pool)
    reply, rest = raw_request(sock_path, line)
    assert reply["ok"] is False and reply["kind"] == "bad_request"
    assert rest == b""  # recv returned EOF: the server closed
    assert pool.routed == []
