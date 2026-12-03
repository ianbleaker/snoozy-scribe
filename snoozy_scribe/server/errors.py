"""Errors of the gateway's Scribe endpoints (`/scribe/v1`).

Standard library only, so dictate.py can raise the dictation exceptions
without importing the web stack, which loads only when the server starts.
"""

from __future__ import annotations


BROWSER_MESSAGE = "Browser requests aren't accepted; call the server from an app."


class ScribeError(Exception):
    """A `/scribe/v1` failure, rendered by the gateway as
    `{"error": {"code", "message"}}` with `status`."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class DictationUnavailable(Exception):
    """The dictation models couldn't be loaded (503 dictation_unavailable)."""


class BadAudio(Exception):
    """The dictation audio couldn't be decoded (400 bad_audio)."""


class AudioTooLong(Exception):
    """The dictation clip is over the length limit (413 audio_too_long)."""


class BadLanguage(Exception):
    """The dictation `language` isn't one Whisper knows (400 bad_request)."""
