"""Settings › Transcription: the transcription choices people change, with a
floating "Transcribe audio…" button (`floating_action`) that opens the
Transcribe audio window (snoozy_scribe/transcribe_window.py).

Every choice is a Settings override (settings_store) over config.yaml, which
transcribe.py, the Transcribe audio window and clean_transcript.py all read,
so it applies to the CLI too. Tuning keys (VAD, mic bleed, confidence thresholds,
filler and hallucination lists, format strings) sit in the collapsed Advanced
area at the bottom (settings_sections/transcription_advanced.py), so they
don't bury the rest. Main thread only.
"""

from __future__ import annotations

from collections.abc import Callable

import AppKit
import Foundation
import objc

from snoozy_scribe import cocoa_ui, model_library, paths, settings_store
from snoozy_scribe import models as local_models
from snoozy_scribe.config import ConfigError, setting, transcription_settings
from snoozy_scribe.local_llm import DEFAULT_TRANSCRIPT_CLEANUP_MODEL
from snoozy_scribe.server import models as server_models
from snoozy_scribe.settings_sections.controls import ON, VocabularyChecklist, set_on
from snoozy_scribe.settings_sections.model_picker import ModelPickerRow, ModelStatus, set_warning, warning_line
from snoozy_scribe.settings_sections.transcription_advanced import TranscriptionAdvanced

LANGUAGES = [
    (settings_store.AUTO_LANGUAGE, "Detect automatically"),
    ("en", "English"),
    ("fr", "French"),
    ("de", "German"),
    ("es", "Spanish"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("nl", "Dutch"),
    ("ja", "Japanese"),
]
CLEANUP = "transcript_cleanup"
NAME_COLUMN = "discord"
SHOWN_COLUMN = "shown"


def _tilde(path) -> str:
    return str(path).replace(str(Foundation.NSHomeDirectory()), "~", 1)


def _has_override(key: str, section: str | None = None) -> bool:
    saved = settings_store.overrides()
    if section is not None:
        saved = saved.get(section)
    return isinstance(saved, dict) and key in saved


class _SpeakerSource(AppKit.NSObject):
    """Data source for the speaker table: rows are [discord name, shown as]."""

    def initWithOwner_(self, owner):
        self = objc.super(_SpeakerSource, self).init()
        if self is None:
            return None
        self._owner = owner
        return self

    def numberOfRowsInTableView_(self, _table):
        return len(self._owner._speakers)

    def tableView_objectValueForTableColumn_row_(self, _table, column, row):
        pair = self._owner._speakers[row]
        return pair[0] if column.identifier() == NAME_COLUMN else pair[1]

    def tableView_setObjectValue_forTableColumn_row_(self, _table, value, column, row):
        pair = self._owner._speakers[row]
        pair[0 if column.identifier() == NAME_COLUMN else 1] = str(value or "").strip()
        self._owner._save_speakers()


class TranscriptionSection:
    title = "Transcription"
    symbol = "waveform"

    def __init__(
        self,
        status: ModelStatus,
        open_transcribe: Callable[[], None],
        show_section: Callable[[str], None] | None = None,
    ) -> None:
        self._status = status
        self._show_section = show_section
        # Shown by the Settings window as a floating glass button over the section.
        self.floating_action = ("Transcribe audio…", open_transcribe)
        self._targets: list = []
        self._pickers: list[ModelPickerRow] = []
        self._speakers: list[list[str]] = []

    # --- build ---------------------------------------------------------------

    def build(self):
        self._advanced = TranscriptionAdvanced(self._targets)
        column = cocoa_ui.stack(
            [self._vocab_group(), self._output_group(), self._speakers_group(), self._speech_group(),
             self._cleanup_group(), self._advanced.view],
            spacing=cocoa_ui.SECTION_SPACING,
            fill=True,
        )
        self._refresh()
        return column

    def _speech_group(self):
        t = self._targets

        whisper = ModelPickerRow(
            "Whisper model",
            self._status,
            t,
            choices=lambda: model_library.choices(
                model_library.SPEECH, server_models.default_model("stt"), whisper=True, cached=self._status.cached_kinds()
            ),
            current=lambda: local_models.transcription_model(settings_store.effective_config_or_empty()),
            default=self._whisper_default,
            has_override=lambda: _has_override("whisper_model"),
            on_pick=lambda repo: settings_store.set_override("whisper_model", repo),
            on_reset=lambda: settings_store.set_override("whisper_model", None),
            kind=model_library.SPEECH,
            whisper=True,
            reveal_models=self._reveal_models,
        )
        self._pickers.append(whisper)
        self._language = cocoa_ui.popup([], lambda _s: self._language_picked(), t, 200)
        return cocoa_ui.group(
            [whisper.view, cocoa_ui.row("Language", self._language)],
            heading="Speech",
            help="Used by Transcribe Audio… and transcribe.py; Dictation picks its own model. "
            "Lists the Whisper models in Models: other speech models lack the scores transcription relies on. "
            "Detecting the language per track can guess wrong on a short first phrase.",
        )

    def _reveal_models(self) -> None:
        if self._show_section is not None:
            self._show_section("Models")

    @staticmethod
    def _whisper_default() -> str:
        return local_models.transcription_model(settings_store.base_config())

    def _vocab_group(self):
        def selected():
            names = settings_store.get("vocabularies")
            return [n for n in names if isinstance(n, str)] if isinstance(names, list) else []

        def set_selected(name, on):
            names = set(selected())
            if on:
                names.add(name)
            else:
                names.discard(name)
            settings_store.set_override("vocabularies", sorted(names))

        self._vocabs = VocabularyChecklist(selected, set_selected, self._targets)
        return cocoa_ui.group(
            [self._vocabs.view],
            heading="Vocabularies",
            help="Used by Transcribe Audio… and transcribe.py (--vocabulary overrides it per run).",
        )

    def _folder_row(self, title: str, key: str, default: str):
        value = cocoa_ui.label("", secondary=True)
        value.setLineBreakMode_(AppKit.NSLineBreakByTruncatingMiddle)
        value.setSelectable_(True)

        def choose(_s):
            current = paths.resolve(settings_store.get(key) or default)
            chosen = cocoa_ui.choose_path(directories=True, initial_dir=str(current))
            if chosen:
                settings_store.set_override(key, _tilde(chosen))

        button = cocoa_ui.button("Choose…", choose, self._targets)
        return cocoa_ui.row(title, value, button), value

    def _output_group(self):
        t = self._targets
        output_row, self._output = self._folder_row("Output folder", "output_dir", paths.DEFAULT_OUTPUT_DIR)
        input_row, self._input = self._folder_row("Drop folder", "input_dir", paths.DEFAULT_INPUT_DIR)
        self._elapsed = cocoa_ui.radio("Elapsed", lambda _s: settings_store.set_override("timestamp_mode", "elapsed"), t)
        self._clock = cocoa_ui.radio("Clock time", lambda _s: settings_store.set_override("timestamp_mode", "clock"), t)
        self._checks = {}
        for key, title in (
            ("show_inaudible_placeholders", "Show [inaudible] placeholders"),
            ("show_bleed_markers", "Mark possible mic bleed"),
            ("save_gui_log", "Save log next to the transcript"),
        ):
            self._checks[key] = cocoa_ui.checkbox(
                title, lambda s, k=key: settings_store.set_override(k, s.state() == ON), t
            )
        self._laughter = cocoa_ui.checkbox(
            "Collapse group laughter", lambda s: settings_store.set_override("collapse_laughter", s.state() == ON), t
        )
        rows = [
            output_row,
            input_row,
            cocoa_ui.row("Timestamps", cocoa_ui.stack([self._elapsed, self._clock], vertical=False, spacing=16)),
            *(cocoa_ui.row(box) for box in self._checks.values()),
            cocoa_ui.row(self._laughter),
        ]
        return cocoa_ui.group(
            rows,
            heading="Output",
            help="Craig exports dropped in the drop folder are picked up automatically. "
            "The Transcribe audio window uses these choices.",
        )

    def _speakers_group(self):
        t = self._targets
        self._source = _SpeakerSource.alloc().initWithOwner_(self)
        table = AppKit.NSTableView.alloc().init()
        for identifier, title in ((NAME_COLUMN, "Discord name"), (SHOWN_COLUMN, "Shown as")):
            col = AppKit.NSTableColumn.alloc().initWithIdentifier_(identifier)
            col.headerCell().setStringValue_(title)
            col.setEditable_(True)
            col.setWidth_(220)
            table.addTableColumn_(col)
        table.setDataSource_(self._source)
        table.setUsesAlternatingRowBackgroundColors_(True)
        table.setColumnAutoresizingStyle_(AppKit.NSTableViewUniformColumnAutoresizingStyle)
        self._table = table
        scroll = cocoa_ui.scroll_view(table, 150)
        scroll.heightAnchor().constraintLessThanOrEqualToConstant_(150).setActive_(True)
        add = cocoa_ui.button("Add", lambda _s: self._add_speaker(), t)
        remove = cocoa_ui.button("Remove", lambda _s: self._remove_speaker(), t)
        self._speaker_warning, self._speaker_warning_text = warning_line()
        box = cocoa_ui.stack([scroll, cocoa_ui.stack([add, remove], vertical=False, spacing=8), self._speaker_warning], spacing=6)
        scroll.leadingAnchor().constraintEqualToAnchor_(box.leadingAnchor()).setActive_(True)
        scroll.trailingAnchor().constraintEqualToAnchor_(box.trailingAnchor()).setActive_(True)
        return cocoa_ui.group(
            [box],
            heading="Speakers",
            help="Maps Craig's Discord usernames (without the #0) to the names shown in transcripts. "
            "Double-click a cell to edit it.",
        )

    def _cleanup_group(self):
        t = self._targets
        model = ModelPickerRow(
            "Cleanup model",
            self._status,
            t,
            choices=lambda: model_library.choices(
                model_library.TEXT, DEFAULT_TRANSCRIPT_CLEANUP_MODEL, cached=self._status.cached_kinds()
            ),
            current=lambda: settings_store.get("model", CLEANUP) or self._cleanup_default(),
            default=self._cleanup_default,
            has_override=lambda: _has_override("model", CLEANUP),
            on_pick=lambda repo: settings_store.set_override("model", repo, CLEANUP),
            on_reset=lambda: settings_store.set_override("model", None, CLEANUP),
            kind=model_library.TEXT,
            reveal_models=self._reveal_models,
        )
        self._pickers.append(model)
        return cocoa_ui.group(
            [model.view],
            heading="Transcript cleanup",
            help="clean_transcript.py's local model pass. Its limits are under Advanced.",
        )

    @staticmethod
    def _cleanup_default() -> str:
        section = settings_store.base_config().get(CLEANUP)
        return (section.get("model") if isinstance(section, dict) else None) or DEFAULT_TRANSCRIPT_CLEANUP_MODEL

    # --- shown / hidden ------------------------------------------------------

    def did_show(self) -> None:
        self._status.add_listener(self._refresh_models)
        settings_store.add_listener(self._refresh)
        self._refresh()
        self._status.rescan()

    def did_hide(self) -> None:
        self._status.remove_listener(self._refresh_models)
        settings_store.remove_listener(self._refresh)

    # --- refreshing ----------------------------------------------------------

    def _refresh(self) -> None:
        config = settings_store.effective_config_or_empty()
        language = settings_store.overrides().get("language", config.get("language") or settings_store.AUTO_LANGUAGE)
        self._language.removeAllItems()
        codes = [code for code, _name in LANGUAGES]
        for code, name in LANGUAGES:
            self._language.addItemWithTitle_(name)
            self._language.lastItem().setRepresentedObject_(code)
        if language not in codes:
            self._language.addItemWithTitle_(str(language))
            self._language.lastItem().setRepresentedObject_(language)
        self._language.selectItemAtIndex_(self._language.indexOfItemWithRepresentedObject_(language))
        self._vocabs.rebuild()
        try:
            shared = transcription_settings(config)
        except ConfigError:
            shared = transcription_settings({})
        self._output.setStringValue_(_tilde(shared.output_dir))
        self._input.setStringValue_(_tilde(shared.input_dir))
        clock = shared.timestamp_mode == "clock"
        set_on(self._clock, clock)
        set_on(self._elapsed, not clock)
        for key, box in self._checks.items():
            set_on(box, getattr(shared, key))
        set_on(self._laughter, bool(setting(config, "collapse_laughter")))
        speaker_map = config.get("speaker_map") if isinstance(config.get("speaker_map"), dict) else {}
        # Keep rows being edited (blank ones aren't saved).
        blanks = [pair for pair in self._speakers if not pair[0]]
        self._speakers = [[str(k), str(v)] for k, v in speaker_map.items()] + blanks
        self._table.reloadData()
        self._advanced.refresh(config)
        self._refresh_models()

    def _refresh_models(self) -> None:
        for row in self._pickers:
            row.refresh()

    # --- actions -------------------------------------------------------------

    def _language_picked(self) -> None:
        settings_store.set_override("language", self._language.selectedItem().representedObject())

    def _add_speaker(self) -> None:
        self._speakers.append(["", ""])
        self._table.reloadData()
        row = len(self._speakers) - 1
        self._table.selectRowIndexes_byExtendingSelection_(AppKit.NSIndexSet.indexSetWithIndex_(row), False)
        self._table.editColumn_row_withEvent_select_(0, row, None, True)

    def _remove_speaker(self) -> None:
        row = self._table.selectedRow()
        if row < 0 or row >= len(self._speakers):
            return
        del self._speakers[row]
        self._save_speakers()
        self._table.reloadData()

    def _save_speakers(self) -> None:
        mapping: dict[str, str] = {}
        duplicates = []
        for name, shown in self._speakers:
            if not name:
                continue
            if name in mapping:
                duplicates.append(name)
            mapping[name] = shown or name
        set_warning(
            self._speaker_warning,
            self._speaker_warning_text,
            f"{', '.join(sorted(set(duplicates)))} listed more than once; the last row wins." if duplicates else None,
        )
        settings_store.set_override("speaker_map", mapping)
