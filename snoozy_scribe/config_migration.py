"""Once: turn a seeded, full config.yaml plus the choices saved in
data/dictation-state.json into the sparse settings store (see
settings_store).

Before the store, config.yaml was seeded as a full copy of
defaults/config.example.yaml, and the app kept its choices apart, in the
state file: Settings' overrides (`settings`), the model server's (`server`),
the hotkeys (`hotkeys`) and the hotkey dictation switch
(`hotkey_dictation`). `migrate_to_sparse()` backs config.yaml up, strips
every value that only came from the seed, applies those four layers with
their old merge rules and removes them from the state. The model server's
API key stays in the state, as do the app's own records and migration flags.

Seeded values are compared with SEEDED, a frozen copy of the example as it
was last seeded, so later edits to the example never change what this
strips.
"""

from __future__ import annotations

import copy
import logging
import shutil

from snoozy_scribe import paths, settings_store
from snoozy_scribe.config import ConfigError
from snoozy_scribe.dictation.state import load_state, update_state

log = logging.getLogger(__name__)

MIGRATED_KEY = "config_sparse_migrated"
BACKUP_PATH = paths.SETTINGS_DIR / "config.yaml.pre-sparse.bak"

# Sections whose seeded values are stripped key by key; anything else is
# stripped only when its whole value equals the seed.
SEEDED_SECTIONS = ("dictation", "transcript_cleanup", "notifications", "server")
# Sections Settings' overrides merged into one level deep (the old
# settings_store.MERGED_SECTIONS); other overrides replaced the whole value.
MERGED_SECTIONS = ("dictation", "transcript_cleanup", "notifications")
HOTKEY_ROLES = ("hotkey", "toggle_hotkey", "add_selection_hotkey")

# The cleanup model an older config.example.yaml seeded, uncommented, into
# new users' config.yaml. Unchosen, so it is stripped; a Settings pick of it
# comes back with the Settings overrides.
OLD_SEEDED_CLEANUP_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
OLD_SEEDED_MODELS = (("dictation", "cleanup_model"), ("transcript_cleanup", "model"))

# defaults/config.example.yaml as yaml.safe_load read it before the sparse
# store. Never update it to match the example.
SEEDED: dict = {
    "speaker_map": {"alice42": "Alice", "someplayer": "Some Player"},
    "language": "en",
    "compression_ratio_threshold": 2.4,
    "logprob_threshold": -1.0,
    "show_inaudible_placeholders": False,
    "bleed_level_gap_db": 4,
    "bleed_min_correlation": 0.3,
    "bleed_text_similarity": 0.6,
    "bleed_max_offset_s": 2,
    "show_bleed_markers": False,
    "save_gui_log": True,
    "keep_awake": True,
    "output_dir": "~/Documents/snoozy-scribe/transcripts",
    "partial_max_age_days": 30,
    "input_dir": "./data/input",
    "vad_min_silence_ms": 800,
    "vad_min_speech_ms": 250,
    "merge_gap_ms": 2000,
    "filler_words": ["so", "you", "um", "uh", "hm", "hmm", "mm", "ah", "eh", "er", "thank you"],
    "backchannel_phrases": [
        "yeah", "yep", "yup", "yes", "okay", "ok", "alright", "all right", "right", "nice", "cool", "sure",
        "wow", "ooh", "oh", "oh yeah", "oh okay", "oh nice", "oh wow", "oh no", "oh my god", "hell yeah",
        "uh-huh", "mm-hmm", "mhm", "true", "gotcha", "got it", "damn",
    ],
    "collapse_laughter": True,
    "laughter_run_gap_ms": 5000,
    "hallucination_phrases": [r"Subtitles by the Amara\.org community", "Thanks? (you )?for watching[.!]?", r"www\.\S+"],
    "timestamp_format": "%H:%M:%S",
    "timestamp_mode": "elapsed",
    "line_format": "[{timestamp}] {speaker}: {text}",
    "dictation": {
        "hotkey": "right_option",
        "toggle_hotkey": "ctrl+option+d",
        "hotkey_dictation": True,
        "cleanup": True,
        "inline_fillers": {
            "en": ["um", "uh", "er", "erm", "ah", "hmm", "mm"],
            "de": ["äh", "ähm", "öh", "öhm", "hm", "hmm", "mm"],
        },
        "filler_preambles": {
            "en": "Um, uh, so, I think we should, uh, hmm, go.",
            "de": "Äh, ähm, also, ich glaube, wir sollten, äh, hm, gehen.",
        },
        "app_context": True,
        "overlay": True,
        "history_size": 20,
    },
    "transcript_cleanup": {"chunk_lines": 30, "min_similarity": 0.8, "max_drop_words": 6},
    "notifications": {
        "loading_chat": True,
        "loading_stt": True,
        "loading_tts": True,
        "loading_dictation": True,
        "loading_preload": False,
    },
    "server": {
        "enabled": False,
        "lan_access": False,
        "port": 52710,
        "idle_minutes": 10,
        "allow_over_memory": False,
    },
}


def _same(a, b) -> bool:
    """Equal, with bools only equal to bools (YAML `true` isn't `1`)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    return a == b


def strip_seeded(config: dict) -> None:
    """Remove every value equal to its SEEDED one, and the old seeded cleanup
    model, in place. Empty sections are left for write_store() to drop."""
    for key in list(config):
        value, seeded = config[key], SEEDED.get(key)
        if key in SEEDED_SECTIONS and isinstance(value, dict) and isinstance(seeded, dict):
            for inner in list(value):
                if inner in seeded and _same(value[inner], seeded[inner]):
                    del value[inner]
        elif key in SEEDED and _same(value, seeded):
            del config[key]
    for section, key in OLD_SEEDED_MODELS:
        values = config.get(section)
        if isinstance(values, dict) and values.get(key) == OLD_SEEDED_CLEANUP_MODEL:
            del values[key]


def apply_settings(config: dict, overrides: dict) -> None:
    """Settings' old overrides, by the old effective_config() rules."""
    for key, value in overrides.items():
        if key in MERGED_SECTIONS and isinstance(value, dict):
            section = config.get(key)
            merged = dict(section) if isinstance(section, dict) else {}
            merged.update(copy.deepcopy(value))
            config[key] = merged
        else:
            config[key] = copy.deepcopy(value)
    if config.get("language") == settings_store.AUTO_LANGUAGE:
        config.pop("language")


def _merge(target: dict, source: dict) -> None:
    for key, value in source.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = copy.deepcopy(value)


def apply_server(config: dict, saved: dict) -> None:
    """The model server's old state choices (but its API key and the old
    `added` lists) merged into config's `server:` section: dicts merge,
    anything else replaces. A `sampling_overrides.<repo>` entry replaces
    config's whole entry, and an empty one deletes it ("use model defaults")."""
    section = config.get("server")
    if not isinstance(section, dict):
        section = {}
        config["server"] = section
    saved = {k: v for k, v in saved.items() if k not in ("api_key", "added")}
    sampling = saved.pop("sampling_overrides", None)
    _merge(section, saved)
    if isinstance(sampling, dict):
        target = section.get("sampling_overrides")
        if not isinstance(target, dict):
            target = {}
            section["sampling_overrides"] = target
        for repo, entry in sampling.items():
            if entry:
                target[repo] = copy.deepcopy(entry)
            else:
                target.pop(repo, None)


def apply_hotkeys(config: dict, hotkeys, hotkey_dictation) -> None:
    """Saved hotkeys into `dictation.<role>` (null deletes: only the
    optional, by default unbound, hotkey could be cleared), and the hotkey
    dictation switch into `dictation.hotkey_dictation`."""
    if not isinstance(hotkeys, dict) and hotkey_dictation is None:
        return
    section = config.get("dictation")
    if not isinstance(section, dict):
        section = {}
        config["dictation"] = section
    for role, spec in (hotkeys or {}).items():
        if role not in HOTKEY_ROLES:
            continue
        if spec is None:
            section.pop(role, None)
        elif isinstance(spec, str):
            section[role] = spec
    if hotkey_dictation is not None:
        section["hotkey_dictation"] = bool(hotkey_dictation)


def migrate_to_sparse() -> None:
    """Once (MIGRATED_KEY): make config.yaml sparse and move the state's
    choices into it. A config.yaml that isn't valid YAML is left alone, and
    the migration tries again next launch."""
    if load_state().get(MIGRATED_KEY) is True:
        return
    path = paths.DEFAULT_CONFIG_PATH
    with settings_store.locked():
        # Another process may have migrated while this one waited.
        if load_state().get(MIGRATED_KEY) is True:
            return
        try:
            config = settings_store.read_store()
        except ConfigError as e:
            log.warning("config.yaml not made sparse yet: %s", e)
            return
        if path.exists() and not BACKUP_PATH.exists():
            shutil.copy2(path, BACKUP_PATH)
        state = load_state()
        server = state.get("server") if isinstance(state.get("server"), dict) else {}
        strip_seeded(config)
        if isinstance(state.get("settings"), dict):
            apply_settings(config, state["settings"])
        apply_server(config, server)
        apply_hotkeys(config, state.get("hotkeys"), state.get("hotkey_dictation"))
        settings_store.prune(config)
        if path.exists() or config:
            settings_store.write_store(config)
        api_key = server.get("api_key")
        update_state(
            settings=None,
            hotkeys=None,
            hotkey_dictation=None,
            server={"api_key": api_key} if api_key else None,
            **{MIGRATED_KEY: True},
        )
    log.info("config.yaml is now the sparse settings store (backup: %s)", BACKUP_PATH.name)
