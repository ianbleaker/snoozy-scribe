"""One-time moves of older saved choices in data/dictation-state.json and
the Settings overrides (#219), run at startup before anything reads them.
Each one keeps its own done flag in the state, so running them again
changes nothing."""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def run() -> None:
    from snoozy_scribe import chat_client, config_migration, model_library
    from snoozy_scribe.server import models

    steps = (
        ("config.yaml", config_migration.migrate_to_sparse),
        ("model library", model_library.migrate),
        ("legacy Whisper model", model_library.migrate_legacy_whisper),
        ("unload settings", models.migrate_model_idle),
        ("Chat window model", chat_client.migrate_default_model),
    )
    for name, migrate in steps:
        try:
            migrate()
        except Exception:
            log.exception("couldn't migrate the saved %s", name)
    models.warn_ignored_idle_keys()
