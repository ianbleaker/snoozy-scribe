"""Run the local LLM cleanup pass over an existing transcript.

Writes <stem>-cleaned.md and <stem>-cleaned.changes.md next to the input.
See docs/audio-file-transcription.md ("LLM cleanup").
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from snoozy_scribe import config_migration, paths
from snoozy_scribe.config import ConfigError, setting
from snoozy_scribe.settings_store import effective_config
from snoozy_scribe.transcript_format import DERIVED_SUFFIXES

# Seconds one chunk's request may take, the engine's start and load included.
CHUNK_TIMEOUT = 300.0


def main() -> None:
    from snoozy_scribe.tls import use_system_trust_store

    use_system_trust_store()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("transcript", type=Path, help="Transcript .md written by transcribe.py")
    parser.add_argument(
        "--config",
        type=Path,
        default=paths.DEFAULT_CONFIG_PATH,
        help=f"Path to config YAML (default: {paths.DEFAULT_CONFIG_PATH})",
    )
    args = parser.parse_args()
    # Show the package's INFO lines (e.g. which cleanup prompt is used), not
    # every library's.
    logging.basicConfig(format="%(message)s")
    logging.getLogger("snoozy_scribe").setLevel(logging.INFO)

    transcript: Path = args.transcript
    if not transcript.is_file():
        sys.exit(f"error: transcript not found: {transcript}")
    if transcript.name.endswith(DERIVED_SUFFIXES):
        sys.exit(f"error: {transcript.name} is a derived file; pass the original transcript .md")

    # Imported after argument checks.
    import httpx
    from tqdm.contrib.logging import logging_redirect_tqdm

    from snoozy_scribe.local_llm import LocalLLM
    from snoozy_scribe.models import resolve_model_path, transcript_cleanup_model
    from snoozy_scribe.server.pool import EngineStartError, PoolError
    from snoozy_scribe.transcript_cleanup import clean_transcript, parse_transcript

    try:
        parse_transcript(transcript.read_text())
    except ValueError as e:
        sys.exit(f"error: {transcript.name}: {e}")

    paths.ensure_user_dirs()
    config_migration.migrate_to_sparse()
    try:
        config = effective_config(args.config)
    except ConfigError as e:
        sys.exit(f"error: {e}")
    model = transcript_cleanup_model(config)

    start_time = time.monotonic()
    resolve_model_path(model, on_download=lambda: print(f"Downloading {model}…"))
    print(f"Loading {model}…")
    # The running app's engine through its lease socket, so the model isn't
    # loaded twice; else its own engine child on a private pool, stopped on
    # exit (#238). A chunk's reply is longer than a dictation's, so it gets
    # more time.
    try:
        # Log lines (which engine is used) print above the progress bar.
        with logging_redirect_tqdm(), LocalLLM.shared(model, timeout=CHUNK_TIMEOUT) as llm:
            result = clean_transcript(
                llm,
                transcript,
                model,
                chunk_lines=setting(config, "chunk_lines", "transcript_cleanup"),
                min_similarity=setting(config, "min_similarity", "transcript_cleanup"),
                max_drop_words=setting(config, "max_drop_words", "transcript_cleanup"),
            )
    except (PoolError, EngineStartError, httpx.HTTPError) as e:
        sys.exit(f"error: {e}")
    elapsed = time.monotonic() - start_time

    print(f"Wrote {result['cleaned_path']}")
    print(f"Wrote {result['changes_path']}")
    print(
        f"Lines sent: {result['lines_sent']}, dropped: {result['dropped']}, "
        f"rewritten: {result['rewritten']}, realigned: {result['realigned']}, "
        f"guard fallbacks: {result['guard_fallbacks']}, "
        f"drops refused: {result['drop_refused']} ({elapsed:.0f}s)"
    )


if __name__ == "__main__":
    main()
