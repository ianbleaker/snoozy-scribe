"""Config loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

# Defaults for keys read in more than one module, so the copies can't drift.
# A default read by only one module stays beside its reader. Never merged into
# load_config()/effective_config() output: an absent key keeps its meaning
# (e.g. no `language` means auto-detect). tests/test_config.py checks these
# against defaults/config.example.yaml.
DEFAULTS = {
    "vad_min_silence_ms": 800,
    "vad_min_speech_ms": 250,
    "timestamp_mode": "elapsed",
    "show_inaudible_placeholders": False,
    "show_bleed_markers": False,
    "save_gui_log": True,
    "dictation": {"idle_minutes": 15, "history_size": 20, "cleanup": True, "app_context": True},
    "transcript_cleanup": {"chunk_lines": 30, "min_similarity": 0.8},
    "notifications": {
        "loading_chat": True,
        "loading_stt": True,
        "loading_tts": True,
        "loading_dictation": True,
        "loading_preload": False,
    },
}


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


def setting(cfg: dict, key: str, section: str | None = None):
    """cfg[section][key] (or cfg[key]) when present, else its DEFAULTS entry.

    Raises KeyError for a key with no DEFAULTS entry, so a typo fails loudly.
    """
    default = (DEFAULTS[section] if section is not None else DEFAULTS)[key]
    source = cfg.get(section) if section is not None else cfg
    if isinstance(source, dict) and key in source:
        return source[key]
    return default


@dataclass(frozen=True)
class TranscriptionSettings:
    """The transcription choices shared by transcribe.py, the
    Transcribe window and Settings › Transcription."""

    # No fallback: transcribe.py errors without one; the window and Settings
    # apply models.DEFAULT_WHISPER_MODEL themselves.
    whisper_model: str | None
    language: str | None
    input_dir: Path
    output_dir: Path
    timestamp_mode: str
    show_inaudible_placeholders: bool
    show_bleed_markers: bool
    save_gui_log: bool


def transcription_settings(cfg: dict) -> TranscriptionSettings:
    """Transcription settings from a loaded config.

    Raises ConfigError for a timestamp_mode other than "clock" or "elapsed".
    """
    from snoozy_scribe import paths

    timestamp_mode = setting(cfg, "timestamp_mode")
    if timestamp_mode not in ("clock", "elapsed"):
        raise ConfigError(f"config `timestamp_mode` must be 'clock' or 'elapsed', got {timestamp_mode!r}")
    return TranscriptionSettings(
        whisper_model=cfg.get("whisper_model"),
        language=cfg.get("language"),
        input_dir=paths.resolve(cfg.get("input_dir", paths.DEFAULT_INPUT_DIR)),
        output_dir=paths.resolve(cfg.get("output_dir", paths.DEFAULT_OUTPUT_DIR)),
        timestamp_mode=timestamp_mode,
        show_inaudible_placeholders=bool(setting(cfg, "show_inaudible_placeholders")),
        show_bleed_markers=bool(setting(cfg, "show_bleed_markers")),
        save_gui_log=bool(setting(cfg, "save_gui_log")),
    )
