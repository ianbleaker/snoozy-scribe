"""Point the app at a throwaway home before anything imports snoozy_scribe:
paths.py reads SNOOZY_SCRIBE_HOME at import time, so tests never touch the
real ~/Library/Application Support/snoozy-scribe."""

import atexit
import json
import os
import shutil
import tempfile

import pytest
import yaml

_HOME = tempfile.mkdtemp(prefix="snoozy-scribe-tests-")
os.environ["SNOOZY_SCRIBE_HOME"] = _HOME
atexit.register(shutil.rmtree, _HOME, ignore_errors=True)

from snoozy_scribe import paths  # noqa: E402

paths.ensure_user_dirs()


from snoozy_scribe.dictation.state import STATE_PATH  # noqa: E402


@pytest.fixture
def store():
    """Restore the default config.yaml and the state file after the test.
    Yields the config path."""
    config_path = paths.DEFAULT_CONFIG_PATH
    saved_config = config_path.read_text() if config_path.exists() else None
    saved_state = STATE_PATH.read_text() if STATE_PATH.exists() else None
    yield config_path
    if saved_config is None:
        config_path.unlink(missing_ok=True)
    else:
        config_path.write_text(saved_config)
    if saved_state is None:
        STATE_PATH.unlink(missing_ok=True)
    else:
        STATE_PATH.write_text(saved_state)


@pytest.fixture
def server():
    """Write config.yaml's `server:` section (plus any other `sections`) and
    the state's API key; restores both files after."""
    config_path = paths.DEFAULT_CONFIG_PATH
    saved_config = config_path.read_text() if config_path.exists() else None
    saved_state = STATE_PATH.read_text() if STATE_PATH.exists() else None

    def write(config=None, api_key=None, **sections):
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATE_PATH.write_text(json.dumps({"server": {"api_key": api_key}} if api_key else {}))
        data = {**sections, **({"server": config} if config is not None else {})}
        config_path.write_text(yaml.safe_dump(data) if data else "")

    yield write
    if saved_config is None:
        config_path.unlink(missing_ok=True)
    else:
        config_path.write_text(saved_config)
    if saved_state is None:
        STATE_PATH.unlink(missing_ok=True)
    else:
        STATE_PATH.write_text(saved_state)


class FakeLease:
    def __init__(self, pool, base_url):
        self.pool = pool
        self.base_url = base_url
        self.loads = []
        self.released = 0

    def load_done(self, ok):
        self.loads.append(ok)

    def release(self):
        self.released += 1


class FakePending:
    def __init__(self, pool, model, role, priority):
        self.pool = pool
        self.model, self.role, self.priority = model, role, priority
        self.cancelled = 0

    def wait(self):
        if self.pool.wait_hook is not None:
            self.pool.wait_hook(self)
        if self.pool.start_error is not None:
            raise self.pool.start_error
        lease = FakeLease(self.pool, self.pool.base_url)
        self.pool.leases.append(lease)
        return lease

    def cancel(self):
        self.cancelled += 1


class FakePool:
    """Stands in for pool.Pool in gateway tests: route() records (model,
    role, priority) and raises `route_error` if set; wait() raises
    `start_error` if set, else returns a FakeLease on `base_url`.
    keep_for_scribe() records (owner, model, stop_old)."""

    def __init__(self, base_url="http://engine.test"):
        self.base_url = base_url
        self.routed = []
        self.pendings = []
        self.leases = []
        self.route_error = None
        self.start_error = None
        self.wait_hook = None
        self.state = "stopped"
        self.rows = []
        self.kept = []

    def keep_for_scribe(self, owner, model, stop_old=True):
        self.kept.append((owner, model, stop_old))

    def route(self, model, role, priority):
        if self.route_error is not None:
            raise self.route_error
        self.routed.append((model, role, priority))
        pending = FakePending(self, model, role, priority)
        self.pendings.append(pending)
        return pending

    def snapshot(self):
        return list(self.rows)

    def pids(self):
        return [row["pid"] for row in self.rows if row.get("pid")]


@pytest.fixture
def fake_pool():
    return FakePool()
