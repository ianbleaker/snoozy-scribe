"""The default config.yaml as a sparse settings store.

settings/config.yaml holds only the keys someone set: Settings writes its
choices there (`set_override`, `update`), and hand edits are read the same
way. Everything absent falls back to the package defaults (config.DEFAULTS
and the defaults next to each reader), so a shipped default change reaches
everyone and "Reset to default" just deletes the key. Every reader of the
default config (the app, transcribe.py, clean_transcript.py, the Transcribe
audio window) goes through `effective_config()`.

A missing default config.yaml is {}. A `language` of "auto" reads as absent
(auto-detect). A config file other than the default one (`--config`) is
read as-is and never written.

Writes take an flock on settings/.config.lock, re-read the file, apply the
change and replace the file atomically, so a hand edit made meanwhile is
kept; a file that isn't valid YAML is never overwritten. Comments in the
file don't survive an app write.

`set_override` and the listeners run on the main thread.
"""

from __future__ import annotations

import contextlib
import copy
import fcntl
import logging
import os
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import yaml

from snoozy_scribe import paths
from snoozy_scribe.config import ConfigError, load_config
from snoozy_scribe.dictation.state import load_state, update_state
from snoozy_scribe.listeners import Listeners

log = logging.getLogger(__name__)

# The last config problem effective_config_or_empty() logged.
_last_warning: str | None = None

KEY = "settings"
MERGED_SECTIONS = ("dictation", "transcript_cleanup", "notifications")
AUTO_LANGUAGE = "auto"
# Taken around every read-change-write of the default config.yaml.
LOCK_PATH = paths.SETTINGS_DIR / ".config.lock"

_listeners = Listeners()


def overrides() -> dict:
    """The saved Settings choices, or {}."""
    saved = load_state().get(KEY)
    return saved if isinstance(saved, dict) else {}


def _is_default(path: Path) -> bool:
    try:
        return Path(path).expanduser().resolve() == paths.DEFAULT_CONFIG_PATH.resolve()
    except OSError:
        return False


def effective_config(path: Path = paths.DEFAULT_CONFIG_PATH) -> dict:
    """The config at `path`, with a `language` of "auto" removed (auto-detect).

    The default config.yaml counts as {} when missing, since nothing seeds
    it. Raises ConfigError like load_config on a bad file, or a missing one
    at another path.
    """
    if _is_default(path):
        config = read_store()
    else:
        config = load_config(path)
    if config.get("language") == AUTO_LANGUAGE:
        config.pop("language")
    return config


def base_config() -> dict:
    """config.yaml alone, without Settings' overrides, or {} when missing or
    bad: what "Reset to default" returns to."""
    try:
        return load_config(paths.DEFAULT_CONFIG_PATH)
    except ConfigError:
        return {}


def effective_config_or_empty() -> dict:
    """effective_config(), or {} (logged) when config.yaml is missing or bad:
    for Settings and worker threads, which must not fail on a bad file."""
    global _last_warning
    try:
        config = effective_config()
    except ConfigError as e:
        # Hot paths (model lookups, Settings refreshes) call this often: log
        # each distinct problem once rather than on every call.
        if str(e) != _last_warning:
            _last_warning = str(e)
            log.warning("ignoring config: %s", e)
        return {}
    _last_warning = None
    return config


def get(key: str, section: str | None = None, default=None):
    """One effective value; config.yaml counts as {} when it is bad."""
    config = effective_config_or_empty()
    if section is not None:
        config = config.get(section)
        if not isinstance(config, dict):
            return default
    return config.get(key, default)


def set_override(key: str, value, section: str | None = None) -> None:
    """Save one choice into the default config.yaml; None deletes the key,
    so the package default applies. A config.yaml that isn't valid YAML is
    left alone: the choice is logged and dropped."""

    def change(config: dict) -> None:
        target = config
        if section is not None:
            target = config.get(section)
            if not isinstance(target, dict):
                target = {}
                config[section] = target
        if value is None:
            target.pop(key, None)
        else:
            target[key] = copy.deepcopy(value)

    try:
        update(change)
    except ConfigError as e:
        log.warning("couldn't save %s: %s", f"{section}.{key}" if section else key, e)
        return
    _listeners.notify()


@contextlib.contextmanager
def locked() -> Iterator[None]:
    """Hold the config.yaml write lock (an flock on LOCK_PATH) for the block.

    Not reentrant: flock locks belong to the open file, so taking it again
    inside the block, in this process or thread, waits forever.
    """
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def read_store() -> dict:
    """The default config.yaml as written, {} when missing. Raises
    ConfigError when it isn't valid YAML or isn't a mapping."""
    try:
        return load_config(paths.DEFAULT_CONFIG_PATH)
    except ConfigError:
        if not paths.DEFAULT_CONFIG_PATH.exists():
            return {}
        raise


def _prune(mapping: dict) -> None:
    """Drop empty dicts, nested ones included. None values stay: a null can
    be a choice (server.models.<role>: null means None)."""
    for key in list(mapping):
        value = mapping[key]
        if isinstance(value, dict):
            _prune(value)
            if not value:
                del mapping[key]


def write_store(config: dict) -> None:
    """Replace the default config.yaml with `config` (empty dicts dropped),
    through a temp file in the same folder. Call it inside locked()."""
    config = copy.deepcopy(config)
    _prune(config)
    path = paths.DEFAULT_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(config, sort_keys=False, allow_unicode=True) if config else ""
    try:
        mode = os.stat(path).st_mode & 0o777
    except FileNotFoundError:
        mode = 0o644
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".config.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(temp, mode)
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def update(change: Callable[[dict], None]) -> None:
    """Apply `change(config)` to the default config.yaml and write it back.

    Under locked(), the file is re-read first, so an edit made by hand since
    the last read is kept. Raises ConfigError, writing nothing, when the
    file on disk isn't valid YAML. `change` must not call update().
    """
    with locked():
        config = read_store()
        change(config)
        write_store(config)


def _section(config: dict, section: str | None) -> dict | None:
    if section is None:
        return config
    found = config.get(section)
    return found if isinstance(found, dict) else None


def is_set(key: str, section: str | None = None) -> bool:
    """Whether the default config.yaml sets `key` (in `section`); False when
    it is missing or bad."""
    try:
        found = _section(read_store(), section)
    except ConfigError:
        return False
    return found is not None and key in found


def without(key: str, section: str | None = None) -> dict:
    """The effective config with `key` (in `section`) removed: what a
    default label shows, since removing the key is what Reset does."""
    config = effective_config_or_empty()
    found = _section(config, section)
    if found is not None:
        found.pop(key, None)
    return config


def add_listener(fn: Callable[[], None]) -> None:
    _listeners.add(fn)


def remove_listener(fn: Callable[[], None]) -> None:
    _listeners.remove(fn)
