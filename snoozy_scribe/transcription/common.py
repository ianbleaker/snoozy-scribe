"""Types and helpers shared across the transcription pipeline modules."""

from __future__ import annotations


class TranscriptionError(Exception):
    """A run can't continue. The message is shown as `error: <message>`."""
