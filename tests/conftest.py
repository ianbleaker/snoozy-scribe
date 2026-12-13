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
def server():
    """Write the `server` state and config sections; restores both files after."""
    config_path = paths.DEFAULT_CONFIG_PATH
    saved_config = config_path.read_text() if config_path.exists() else None
    saved_state = STATE_PATH.read_text() if STATE_PATH.exists() else None

    def write(state=None, config=None):
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATE_PATH.write_text(json.dumps({"server": state} if state is not None else {}))
        config_path.write_text(yaml.safe_dump({"server": config}) if config is not None else "{}\n")

    yield write
    if saved_config is None:
        config_path.unlink(missing_ok=True)
    else:
        config_path.write_text(saved_config)
    if saved_state is None:
        STATE_PATH.unlink(missing_ok=True)
    else:
        STATE_PATH.write_text(saved_state)
