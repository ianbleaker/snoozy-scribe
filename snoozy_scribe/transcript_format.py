"""Transcript markers and file names, shared by the writer and the cleanup pass.

Stdlib only, so `clean_transcript.py` and `transcript_cleanup.py` can use it
without pulling in Whisper.
"""

from __future__ import annotations

import re

# Text of the single line a multi-speaker laughter run collapses to.
LAUGHTER_MARKER = "[laughter]"
# Stand-in line for a flagged segment when inline placeholders are on.
INAUDIBLE_PLACEHOLDER = "!! [inaudible]"


def bleed_marker(louder_name: str) -> str:
    """Prefix for a segment kept as possible mic bleed from `louder_name`."""
    return f"[possible bleed: {louder_name}] "


BLEED_PREFIX_RE = re.compile(r"^\[possible bleed: [^\]]*\] ")

# Companion files written next to `<slug>.md`.
ERRORS_SUFFIX = ".errors.md"
PRUNED_SUFFIX = ".pruned.md"
# The LLM cleanup pass writes `<stem>-cleaned.md` and `<stem>-cleaned.changes.md`.
CLEANED_SUFFIX = "-cleaned.md"
CHANGES_SUFFIX = ".changes.md"
# Timed outputs written on request (--output-format).
TIMED_JSON_SUFFIX = ".json"
SRT_SUFFIX = ".srt"
VTT_SUFFIX = ".vtt"
# Files that are never an original transcript.
DERIVED_SUFFIXES = (CLEANED_SUFFIX, CHANGES_SUFFIX, PRUNED_SUFFIX, ERRORS_SUFFIX)


def slugify(title: str) -> str:
    """File-name slug for a transcript title."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
