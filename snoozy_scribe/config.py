"""Config loading."""

from __future__ import annotations

import copy
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import yaml

# Defaults for keys read in more than one module or shown in Settings, so the
# copies can't drift. Never merged into load_config()/effective_config()
# output: an absent key keeps its meaning (e.g. no `language` means
# auto-detect). tests/test_config.py checks these against
# defaults/config.example.yaml.
DEFAULTS = {
    "vad_min_silence_ms": 800,
    "vad_min_speech_ms": 250,
    # Both match Whisper's own transcribe defaults: a segment past either
    # after Whisper's temperature retries is flagged as a failed decode
    # (see snoozy_scribe/transcription/common.py).
    "compression_ratio_threshold": 2.4,
    "logprob_threshold": -1.0,
    # None: Whisper's single resample per temperature retry.
    "best_of": None,
    "partial_max_age_days": 30,
    "merge_gap_ms": 2000,
    "timestamp_format": "%H:%M:%S",
    "line_format": "[{timestamp}] {speaker}: {text}",
    # Extra files written next to the Markdown: any of "json", "srt", "vtt".
    "output_formats": [],
    # Caption cue limits (mainstream subtitle-guide values).
    "caption_max_line_chars": 42,
    "caption_max_lines": 2,
    "caption_max_duration_ms": 7000,
    "caption_min_duration_ms": 1000,
    "filler_words": ["so", "you", "um", "uh", "hm", "hmm", "mm", "ah", "eh", "er", "thank you"],
    # Whole-line reactions that add nothing when said over another speaker
    # (see transcription/merge.py merge_tracks()).
    "backchannel_phrases": [
        "yeah", "yep", "yup", "yes", "okay", "ok", "alright", "all right", "right", "nice", "cool",
        "sure", "wow", "ooh", "oh", "oh yeah", "oh okay", "oh nice", "oh wow", "oh no", "oh my god",
        "hell yeah", "uh-huh", "mm-hmm", "mhm", "true", "gotcha", "got it", "damn",
    ],
    "collapse_laughter": True,
    "laughter_run_gap_ms": 5000,
    # Stock phrases Whisper emits from its training data on near-silent or
    # noisy audio, removed as case-insensitive regexes from each segment.
    # Kept narrow on purpose: only phrases nobody says at a game table (so not
    # "See you next time!", which belongs in `filler_words`). A configured
    # list replaces this one rather than extending it.
    "hallucination_phrases": [
        r"Subtitles by the Amara\.org community",
        r"Thanks? (you )?for watching[.!]?",
        r"www\.\S+",
    ],
    "bleed_level_gap_db": 4,
    "bleed_min_correlation": 0.3,
    "bleed_text_similarity": 0.6,
    "bleed_max_offset_s": 2,
    "timestamp_mode": "elapsed",
    "show_inaudible_placeholders": False,
    "show_bleed_markers": False,
    "save_gui_log": True,
    "keep_awake": True,
    "dictation": {
        "history_size": 20,
        "cleanup": True,
        "app_context": True,
        # Per language code; see per_language() for how config merges over them.
        "inline_fillers": {
            "en": ["um", "uh", "er", "erm", "ah", "hmm", "mm"],
            "de": ["äh", "ähm", "öh", "öhm", "hm", "hmm", "mm"],
        },
        "filler_preambles": {
            "en": "Um, uh, so, I think we should, uh, hmm, go.",
            "de": "Äh, ähm, also, ich glaube, wir sollten, äh, hm, gehen.",
        },
    },
    "transcript_cleanup": {"chunk_lines": 30, "min_similarity": 0.8, "max_drop_words": 6},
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


# str(path) -> (stat key, parsed mapping); see load_config.
_cache: dict[str, tuple[tuple[int, int, int, int], dict]] = {}
_cache_lock = threading.Lock()


def load_config(path: Path) -> dict:
    """Load a YAML config mapping. An empty file is `{}`.

    Results are cached until the file's stat (mtime, ctime, size, inode)
    changes, so an edit takes effect on the next call. Each call returns a
    deep copy, so a caller may mutate it.

    Raises ConfigError if the file is missing, isn't valid YAML, or isn't
    a mapping. Errors are never cached.
    """
    try:
        st = os.stat(path)
    except FileNotFoundError:
        raise ConfigError(f"config file not found at {path}.") from None
    key = (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino)
    name = str(path)
    with _cache_lock:
        hit = _cache.get(name)
    if hit is not None and hit[0] == key:
        return copy.deepcopy(hit[1])
    try:
        config = yaml.safe_load(Path(path).read_text())
    except yaml.YAMLError as e:
        raise ConfigError(f"{path} is not valid YAML: {e}") from e
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ConfigError(f"{path} must be a mapping of config keys.")
    with _cache_lock:
        _cache[name] = (key, config)
    return copy.deepcopy(config)


def setting(cfg: dict, key: str, section: str | None = None):
    """cfg[section][key] (or cfg[key]) when present, else its DEFAULTS entry.

    A list or dict default comes back as a copy, so a caller can't change
    DEFAULTS. Raises KeyError for a key with no DEFAULTS entry, so a typo
    fails loudly.
    """
    default = (DEFAULTS[section] if section is not None else DEFAULTS)[key]
    source = cfg.get(section) if section is not None else cfg
    if isinstance(source, dict) and key in source:
        return source[key]
    return copy.deepcopy(default)


def per_language(cfg: dict, key: str, section: str = "dictation") -> dict:
    """A per-language map (language code → value): a fresh copy of the
    DEFAULTS map with the configured value merged over it.

    A configured mapping replaces only the languages it names (codes
    lowercased); the rest keep their defaults, so `de: []` turns German off
    and leaves English alone. Any other non-null value is the legacy flat
    form and replaces English only. Raises KeyError for an unknown key.
    """
    merged = copy.deepcopy(DEFAULTS[section][key])
    source = cfg.get(section)
    value = source.get(key) if isinstance(source, dict) else None
    if isinstance(value, dict):
        merged.update({str(lang).lower(): v for lang, v in value.items()})
    elif value is not None:
        merged["en"] = value
    return merged


@dataclass(frozen=True)
class TranscriptionSettings:
    """The transcription choices shared by transcribe.py, Settings ›
    Transcription and the Transcribe audio window (read when a run starts)."""

    # No fallback here: models.transcription_model() picks the default (and
    # replaces a stale repo in the older MLX Whisper layout) for transcribe.py
    # and Settings.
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
