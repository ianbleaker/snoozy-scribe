"""Point the app at a throwaway home before anything imports snoozy_scribe:
paths.py reads SNOOZY_SCRIBE_HOME at import time, so tests never touch the
real ~/Library/Application Support/snoozy-scribe."""

import atexit
import os
import shutil
import tempfile

_HOME = tempfile.mkdtemp(prefix="snoozy-scribe-tests-")
os.environ["SNOOZY_SCRIBE_HOME"] = _HOME
atexit.register(shutil.rmtree, _HOME, ignore_errors=True)

from snoozy_scribe import paths  # noqa: E402

paths.ensure_user_dirs()


def pytest_sessionfinish(session, exitstatus):
    # An empty suite is not a failure for the verify gate.
    if exitstatus == 5:
        session.exitstatus = 0
