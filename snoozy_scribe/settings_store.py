"""Settings choices layered over config.yaml.

Settings saves what the user changes into the `settings` dict of
data/dictation-state.json, shaped like config.yaml. `effective_config()`
merges it over config.yaml, and every reader of the default config (the
app, transcribe.py, clean_transcript.py, the Transcribe audio window) goes
through it, so a choice made in Settings applies everywhere. config.yaml
itself is never written: it stays the user's hand-edited defaults.

Merge rules: the `dictation`, `transcript_cleanup` and `notifications`
sections merge one level deep; every other key is replaced whole, so removing a speaker or a
vocabulary works. A `language` of "auto" means the key is absent (auto-
detect), since storing None would delete the override instead. A config
file other than the default one is returned as-is.

`set_override` and the listeners run on the main thread.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from pathlib import Path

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
    """config.yaml at `path`, with Settings' overrides applied when it is the
    default config. Raises ConfigError like load_config on a missing or bad file."""
    config = load_config(path)
    if not _is_default(path):
        return config
    config = copy.deepcopy(config)
    for key, value in overrides().items():
        if key in MERGED_SECTIONS and isinstance(value, dict):
            section = config.get(key)
            merged = dict(section) if isinstance(section, dict) else {}
            merged.update(value)
            config[key] = merged
        else:
            config[key] = copy.deepcopy(value)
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
    """Save one choice; None removes it, falling back to config.yaml."""
    saved = copy.deepcopy(overrides())
    if section is None:
        target = saved
    else:
        target = saved.get(section)
        if not isinstance(target, dict):
            target = {}
        saved[section] = target
    if value is None:
        target.pop(key, None)
    else:
        target[key] = value
    if section is not None and not target:
        saved.pop(section, None)
    update_state(**{KEY: saved or None})
    _listeners.notify()


def add_listener(fn: Callable[[], None]) -> None:
    _listeners.add(fn)


def remove_listener(fn: Callable[[], None]) -> None:
    _listeners.remove(fn)
