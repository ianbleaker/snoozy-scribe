"""Config loading."""

from __future__ import annotations

from pathlib import Path

import yaml


class ConfigError(Exception):
    """config.yaml is missing, isn't valid YAML, or isn't a mapping.

    Library code raises it; only the CLI entry points turn it into an exit.
    """


def load_config(path: Path) -> dict:
    """Load a YAML config mapping. An empty file is `{}`.

    Raises ConfigError if the file is missing, isn't valid YAML, or isn't
    a mapping.
    """
    if not path.exists():
        raise ConfigError(f"config file not found at {path}.")
    try:
        config = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        raise ConfigError(f"{path} is not valid YAML: {e}") from e
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ConfigError(f"{path} must be a mapping of config keys.")
    return config
