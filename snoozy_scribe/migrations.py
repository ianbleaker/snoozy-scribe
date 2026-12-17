"""One-time moves of older saved choices in data/dictation-state.json and
the Settings overrides (#219), run at startup before anything reads them.
Each one keeps its own done flag in the state, so running them again
changes nothing."""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def run() -> None:
    from snoozy_scribe import model_library

    for name, migrate in (("model library", model_library.migrate),):
        try:
            migrate()
        except Exception:
            log.exception("couldn't migrate the saved %s", name)
