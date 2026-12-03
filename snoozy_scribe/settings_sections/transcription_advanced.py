"""Settings › Transcription › Advanced: the tuning knobs, lists and format
strings, in a disclosure at the bottom of the section, collapsed on build.

Every value is a Settings override (settings_store) over config.yaml, shown
from config.setting(), so an unset key shows its built-in default. "Reset to
defaults" removes the overrides for exactly the keys this area's controls
write. Main thread only.
"""

from __future__ import annotations

from collections.abc import Callable

import AppKit

from snoozy_scribe import cocoa_ui, settings_store
from snoozy_scribe.config import setting
from snoozy_scribe.settings_sections.controls import ListField, NumberField, advanced_area
from snoozy_scribe.settings_sections.model_picker import set_warning, warning_line
from snoozy_scribe.text_filters import compile_hallucination_patterns

CLEANUP = "transcript_cleanup"

def validate_hallucination_phrases(values: list[str]) -> str | None:
    try:
        compile_hallucination_patterns(values)
    except ValueError as e:
        return str(e)
    return None


def validate_line_format(value: str) -> str | None:
    try:
        value.format(timestamp="t", speaker="s", text="x")
    except (KeyError, ValueError, IndexError, AttributeError) as e:
        return f"{value!r} isn't a usable line format ({e}). Use {{timestamp}}, {{speaker}} and {{text}}."
    return None


class _TextSetting:
    """A text field committed when editing ends. An empty value, or one
    `validate` rejects (an inline warning under it, cleared on the next
    edit), reverts to the last good value. `view` holds both."""

    def __init__(self, on_commit: Callable[[str], None], targets: list, validate=None, width: float = 260) -> None:
        self._on_commit = on_commit
        self._validate = validate
        self._value = ""
        self._warning, self._warning_text = warning_line()
        self._warning_text.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        self._warning_text.setMaximumNumberOfLines_(0)
        self._warning_text.setPreferredMaxLayoutWidth_(width - 16)
        self._delegate = cocoa_ui.Delegate(text_changed=lambda _n: set_warning(self._warning, self._warning_text, None))
        targets.append(self._delegate)
        self.field = cocoa_ui.text_field(delegate=self._delegate)
        self.field.setTranslatesAutoresizingMaskIntoConstraints_(False)
        self.field.widthAnchor().constraintEqualToConstant_(width).setActive_(True)
        target = cocoa_ui.ActionTarget(lambda _s: self._commit())
        targets.append(target)
        self.field.setTarget_(target)
        self.field.setAction_("perform:")
        # The action fires on Return and on losing focus after an edit.
        self.field.cell().setSendsActionOnEndEditing_(True)
        self.view = cocoa_ui.stack([self.field, self._warning], spacing=4)

    def set_value(self, value) -> None:
        self._value = value if isinstance(value, str) else ""
        self.field.setStringValue_(self._value)

    def _commit(self) -> None:
        text = self.field.stringValue()
        if text == self._value:
            return
        if not text.strip():
            self.set_value(self._value)
            return
        error = self._validate(text) if self._validate is not None else None
        if error:
            self.set_value(self._value)
            set_warning(self._warning, self._warning_text, error)
            return
        self._value = text
        self._on_commit(text)


class TranscriptionAdvanced:
    """`view` is the Advanced disclosure; call `refresh(config)` with the
    effective config whenever settings change."""

    def __init__(self, targets: list) -> None:
        self._targets = targets
        self._numbers: list[tuple[NumberField, str, str | None]] = []
        self._lists: list[tuple[ListField, str]] = []
        self._texts: list[tuple[_TextSetting, str]] = []
        self.view = advanced_area(self._build(), self._reset, targets)

    # --- build ---------------------------------------------------------------

    def _number(self, title: str, key: str, minimum, maximum, integer=True, section=None, unit=None):
        field = NumberField(
            lambda v: settings_store.set_override(key, v, section),
            self._targets,
            minimum=minimum,
            maximum=maximum,
            integer=integer,
        )
        self._numbers.append((field, key, section))
        controls = [field.field] + ([cocoa_ui.label(unit, secondary=True)] if unit else [])
        return cocoa_ui.row(title, *controls)

    def _list(self, title: str, key: str, validate=None):
        field = ListField(lambda v: settings_store.set_override(key, v), self._targets, validate=validate)
        self._lists.append((field, key))
        return cocoa_ui.row(title, field.view)

    def _text(self, title: str, key: str, validate=None):
        field = _TextSetting(lambda v: settings_store.set_override(key, v), self._targets, validate)
        self._texts.append((field, key))
        return cocoa_ui.row(title, field.view)

    def _build(self):
        self._best_of = NumberField(self._best_of_committed, self._targets, minimum=1, maximum=10)
        decoding = cocoa_ui.group(
            [
                self._number("Compression ratio threshold", "compression_ratio_threshold", 1.0, 5.0, integer=False),
                self._number("Log-probability threshold", "logprob_threshold", -5.0, 0.0, integer=False),
                cocoa_ui.row("Decodes per retry", self._best_of.field),
            ],
            heading="Decoding",
            help="A segment past either threshold after mlx-whisper's retries is flagged for review. "
            "Decodes per retry: 1 = a single resample; more ranks several, slower and not recommended.",
        )
        speech = cocoa_ui.group(
            [
                self._number("Minimum pause", "vad_min_silence_ms", 100, 5000, unit="ms"),
                self._number("Minimum speech", "vad_min_speech_ms", 50, 2000, unit="ms"),
                self._number("Merge same-speaker gap", "merge_gap_ms", 0, 10000, unit="ms"),
            ],
            heading="Speech detection",
            help="Pauses split speech into regions before Whisper; shorter speech is dropped. "
            "One speaker's segments closer than the merge gap join into one line.",
        )
        bleed = cocoa_ui.group(
            [
                self._number("Level gap", "bleed_level_gap_db", 0, 30, integer=False, unit="dB"),
                self._number("Minimum correlation", "bleed_min_correlation", 0, 1, integer=False),
                self._number("Text similarity", "bleed_text_similarity", 0, 1, integer=False),
                self._number("Maximum offset", "bleed_max_offset_s", 0, 10, integer=False, unit="s"),
            ],
            heading="Mic bleed",
            help="A matching pair across two tracks is dropped as bleed only when the audio shows an attenuated, "
            "correlated copy. Tune from transcribe.py --verbose output.",
        )
        filtering = cocoa_ui.group(
            [
                self._list("Filler words", "filler_words"),
                self._list("Backchannel phrases", "backchannel_phrases"),
                self._list("Hallucination phrases", "hallucination_phrases", validate_hallucination_phrases),
                self._number("Laughter run gap", "laughter_run_gap_ms", 0, 30000, unit="ms"),
            ],
            heading="Line filtering",
            help="One entry per line; an empty list turns that filter off. Fillers drop a line that is only "
            "fillers; backchannels drop a reaction said over someone; hallucination phrases are regexes "
            "removed from every segment.",
        )
        fmt = cocoa_ui.group(
            [
                self._text("Timestamp format", "timestamp_format"),
                self._text("Line format", "line_format", validate_line_format),
            ],
            heading="Format",
            help="Timestamp: a strftime() format. Line: {timestamp}, {speaker} and {text}, Markdown allowed.",
        )
        cache = cocoa_ui.group(
            [self._number("Prune unused segments after", "partial_max_age_days", 0, 3650, unit="days")],
            heading="Cache",
            help="0 turns automatic pruning off.",
        )
        cleanup = cocoa_ui.group(
            [
                self._number("Lines per call", "chunk_lines", 1, 200, section=CLEANUP),
                self._number("Minimum similarity", "min_similarity", 0, 1, integer=False, section=CLEANUP),
                self._number("Longest droppable line", "max_drop_words", 0, 100, section=CLEANUP, unit="words"),
            ],
            heading="Transcript cleanup",
            help="A rewrite less similar to the original line than the minimum (0–1) is discarded. "
            "A longer line the model asks to drop is kept.",
        )
        return [decoding, speech, bleed, filtering, fmt, cache, cleanup]

    # --- refresh and actions -------------------------------------------------

    def refresh(self, config: dict) -> None:
        for field, key, section in self._numbers:
            field.set_value(setting(config, key, section))
        best_of = setting(config, "best_of")
        self._best_of.set_value(1 if best_of is None else best_of)
        for field, key in self._lists:
            field.set_values(setting(config, key))
        for field, key in self._texts:
            field.set_value(setting(config, key))

    @staticmethod
    def _best_of_committed(value: int) -> None:
        settings_store.set_override("best_of", None if value == 1 else value)

    def keys(self) -> list[tuple[str, str | None]]:
        """(key, section) for every override this area writes."""
        return [
            *((key, section) for _f, key, section in self._numbers),
            ("best_of", None),
            *((key, None) for _f, key in self._lists),
            *((key, None) for _f, key in self._texts),
        ]

    def _reset(self) -> None:
        for key, section in self.keys():
            settings_store.set_override(key, None, section)
