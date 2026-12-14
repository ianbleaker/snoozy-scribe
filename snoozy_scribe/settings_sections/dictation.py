"""Settings › Dictation: hotkeys, vocabularies, the speech and cleanup
models, the dictation pill and when models unload.

Hotkeys validate and save through HotkeyBindings. Vocabulary ticks are the
`vocabularies` list in data/dictation-state.json. Every other choice is a
Settings override (settings_store) under `dictation`, which the app applies
live (see DictateApp._settings_changed). Pill colours write through
AppearanceSettings, whose listeners restyle the pill and the preview.
Main thread only.
"""

from __future__ import annotations

from collections.abc import Callable

import AppKit
import objc

from snoozy_scribe import cocoa_ui, settings_store
from snoozy_scribe import models as local_models
from snoozy_scribe.config import per_language, setting
from snoozy_scribe.dictation import appearance as appearance_mod
from snoozy_scribe.dictation.appearance import COLOR_IDS, AppearanceSettings
from snoozy_scribe.dictation.cleanup import open_prompt_override
from snoozy_scribe.dictation.hotkey_bindings import (
    HOTKEY_ROLES,
    hotkey_dictation_enabled,
    set_hotkey_dictation,
)
from snoozy_scribe.dictation.hotkeys import display_binding
from snoozy_scribe.dictation.overlay import HEIGHT, Pill
from snoozy_scribe.dictation.vocab_state import get_selected_vocabularies, set_vocabulary_selected
from snoozy_scribe.local_llm import DEFAULT_CLEANUP_MODEL
from snoozy_scribe.server import models as server_models
from snoozy_scribe.server.models import NEVER
from snoozy_scribe.settings_sections.model_server import IDLE_CHOICES
from snoozy_scribe.settings_sections.controls import (
    ListField,
    NumberField,
    TextSetting,
    VocabularyChecklist,
    advanced_area,
    set_on,
    switch,
)
from snoozy_scribe.settings_sections.model_picker import ModelPickerRow, ModelStatus
from snoozy_scribe.settings_sections.transcription import LANGUAGES

CAPTURE_TEXT = "Press a key or mouse button… Esc cancels"
SWATCH = 22
SECTION = "dictation"


class _Swatch(AppKit.NSView):
    """A round colour swatch, ringed when selected; a click calls `on_pick`."""

    def initWithColorId_onPick_(self, color_id, on_pick):
        self = objc.super(_Swatch, self).initWithFrame_(AppKit.NSMakeRect(0, 0, SWATCH, SWATCH))
        if self is None:
            return None
        self._color_id = color_id
        self._on_pick = on_pick
        self._selected = False
        self.setToolTip_("Accent" if color_id == "accent" else color_id.capitalize())
        self.setTranslatesAutoresizingMaskIntoConstraints_(False)
        self.widthAnchor().constraintEqualToConstant_(SWATCH).setActive_(True)
        self.heightAnchor().constraintEqualToConstant_(SWATCH).setActive_(True)
        return self

    def setSelected_(self, selected):
        self._selected = bool(selected)
        self.setNeedsDisplay_(True)

    def drawRect_(self, _rect):
        bounds = AppKit.NSInsetRect(self.bounds(), 3, 3)
        appearance_mod.color(self._color_id).setFill()
        AppKit.NSBezierPath.bezierPathWithOvalInRect_(bounds).fill()
        if self._selected:
            AppKit.NSColor.labelColor().setStroke()
            ring = AppKit.NSBezierPath.bezierPathWithOvalInRect_(AppKit.NSInsetRect(self.bounds(), 1, 1))
            ring.setLineWidth_(1.5)
            ring.stroke()

    def mouseDown_(self, _event):
        self._on_pick(self._color_id)

    def acceptsFirstMouse_(self, _event):
        return True


def _dictation(key: str, default=None):
    return settings_store.get(key, SECTION, default)


def _dictation_setting(key: str):
    """An effective dictation value, else its config.DEFAULTS entry."""
    return setting(settings_store.effective_config_or_empty(), key, SECTION)


def idle_popup_key(value) -> str:
    """A Memory idle popup's item key for a stored value: "never", or its
    minutes ("15", "7.5"). A value that's neither shows as the default."""
    if value == NEVER:
        return NEVER
    if not isinstance(value, bool) and isinstance(value, (int, float)) and value > 0:
        return f"{float(value):g}"
    return f"{float(setting({}, 'idle_minutes', SECTION)):g}"


def _has_override(key: str) -> bool:
    saved = settings_store.overrides().get(SECTION)
    return isinstance(saved, dict) and key in saved


def _base_dictation() -> dict:
    section = settings_store.base_config().get(SECTION)
    return section if isinstance(section, dict) else {}


def _whisper_default() -> str:
    """Dictation's speech model with no override: config.yaml's
    dictation.whisper_model, else Model Server's speech-to-text default."""
    return local_models.dictation_models(settings_store.base_config())[0]


def _cleanup_default() -> str:
    """The cleanup model with no override, shown even while cleanup is off."""
    base = settings_store.base_config()
    base["dictation"] = {**_base_dictation(), "cleanup": True}
    return local_models.dictation_models(base)[1]


class DictationSection:
    title = "Dictation"
    symbol = "mic"

    def __init__(
        self,
        bindings,
        appearance: AppearanceSettings,
        status: ModelStatus,
        show_section: Callable[[str], None] | None = None,
    ) -> None:
        self._bindings = bindings
        self._settings = appearance
        self._status = status
        self._show_section = show_section
        self._targets: list = []
        self._values: dict[str, AppKit.NSTextField] = {}
        self._clear: AppKit.NSButton | None = None
        self._swatches: dict[str, list[_Swatch]] = {}
        self._pills: list[tuple[Pill, str]] = []
        self._pickers: list[ModelPickerRow] = []

    # --- build ---------------------------------------------------------------

    def build(self):
        column = cocoa_ui.stack(
            [self._hotkeys_group(), self._vocab_group(), self._models_group(), self._cleanup_group(),
             self._pill_group(), self._memory_group(), self._advanced_area()],
            spacing=cocoa_ui.SECTION_SPACING,
            fill=True,
        )
        self._refresh()
        return column

    def _hotkeys_group(self):
        t = self._targets
        self._switch = switch(lambda on: (set_hotkey_dictation(on), self._refresh()), t)
        rows = [cocoa_ui.row("Hotkey dictation", self._switch)]
        for role, (label, _hold, default) in HOTKEY_ROLES.items():
            value = cocoa_ui.label("", secondary=True)
            value.setFont_(AppKit.NSFont.monospacedDigitSystemFontOfSize_weight_(13, AppKit.NSFontWeightRegular))
            self._values[role] = value
            controls = [value, cocoa_ui.button("Change…", lambda _s, r=role: self._bindings.capture(r, inline=True), t)]
            if default is None:
                self._clear = cocoa_ui.button("Clear", lambda _s, r=role: self._bindings.clear(r), t)
                controls.append(self._clear)
            rows.append(cocoa_ui.row(label, *controls))
        rows.append(cocoa_ui.row("", cocoa_ui.button("Reset to config defaults", lambda _s: self._reset_hotkeys(), t)))
        return cocoa_ui.group(
            rows,
            heading="Hotkeys",
            help="Off ignores the hold and toggle hotkeys. Other apps can still dictate through the model server. "
            "Hold to talk takes a modifier, key or mouse button held down; the others take a key, chord or button. "
            "Choices here override config.yaml.",
        )

    def _vocab_group(self):
        def show_vocabulary():
            if self._show_section is not None:
                self._show_section("Vocabulary")

        self._vocabs = VocabularyChecklist(
            get_selected_vocabularies, set_vocabulary_selected, self._targets, on_empty=show_vocabulary
        )
        return cocoa_ui.group(
            [self._vocabs.view],
            heading="Vocabularies",
            help="Terms from the ticked vocabularies correct what Whisper hears. Edit them in Vocabulary.",
        )

    def _model_row(self, label: str, key: str, choices, default, on_other=None) -> ModelPickerRow:
        row = ModelPickerRow(
            label,
            self._status,
            self._targets,
            choices=choices,
            current=lambda: _dictation(key) or default(),
            default=default,
            has_override=lambda: _has_override(key),
            on_pick=lambda repo: settings_store.set_override(key, repo, SECTION),
            on_reset=lambda: settings_store.set_override(key, None, SECTION),
            on_other=on_other,
        )
        self._pickers.append(row)
        return row

    def _models_group(self):
        def other(repo):
            # One list with Model Server's speech-to-text, so dictation can use it.
            server_models.add_choice("stt", repo)
            settings_store.set_override("whisper_model", repo, SECTION)

        row = self._model_row(
            "Model", "whisper_model", local_models.dictation_speech_choices, _whisper_default, on_other=other
        )
        return cocoa_ui.group(
            [row.view],
            heading="Speech model",
            help="Separate from Transcription's model. Same list as Model Server's speech-to-text models.",
        )

    def _cleanup_group(self):
        t = self._targets
        self._cleanup = switch(lambda on: settings_store.set_override("cleanup", on, SECTION), t)
        self._context = cocoa_ui.checkbox(
            "Use the app and window name",
            lambda s: settings_store.set_override("app_context", s.state() == AppKit.NSControlStateValueOn, SECTION),
            t,
        )
        edit = cocoa_ui.button("Edit Prompt…", lambda _s: open_prompt_override("dictation-cleanup.md"), t)
        row = self._model_row("Cleanup model", "cleanup_model", lambda: [DEFAULT_CLEANUP_MODEL], _cleanup_default)
        return cocoa_ui.group(
            [cocoa_ui.row("Clean up punctuation and self-corrections", self._cleanup), row.view,
             cocoa_ui.row(self._context, edit)],
            heading="Cleanup",
            help="Off pastes Whisper's text as-is. The app and window name help match that app's style; "
            "only the name and title are sent to the local model.",
        )

    def _pill_group(self):
        s = self._settings
        t = self._targets
        self._overlay = switch(lambda on: settings_store.set_override("overlay", on, SECTION), t)
        self._glow = switch(lambda on: s.set(message_glow=on), t)
        self._glow_row = self._swatch_row("Message glow colour", "message_glow_color")
        rows = [
            cocoa_ui.row("Show pill", self._overlay),
            self._swatch_row("Recording", "recording_color"),
            self._swatch_row("Transcribing", "transcribing_color"),
            cocoa_ui.row("Glow on messages", self._glow),
            self._glow_row,
            self._preview(),
        ]
        group = cocoa_ui.group(
            rows,
            heading="Dictation pill",
            help="Messages appear at the toast position set in General. Showing or hiding the pill "
            "takes effect after relaunch; without it, messages go to Notification Center.",
        )
        # The glow colour row's separator hides with it.
        self._glow_holder = self._glow_row.superview()
        siblings = list(self._glow_holder.superview().arrangedSubviews())
        self._glow_line = siblings[siblings.index(self._glow_holder) - 1]
        return group

    def _memory_group(self):
        t = self._targets
        # Whisper (in-process) and the cleanup engine (#196) idle out
        # independently; each popup is "<key>" in the dictation section.
        self._idle_popups = {
            key: cocoa_ui.popup([], lambda s, k=key: self._idle_picked(k, s), t, 200)
            for key in ("idle_minutes", "cleanup_idle_minutes")
        }
        self._history = NumberField(
            lambda v: settings_store.set_override("history_size", v, SECTION), t, minimum=1, maximum=200
        )
        return cocoa_ui.group(
            [
                cocoa_ui.row("Unload speech model after", self._idle_popups["idle_minutes"]),
                cocoa_ui.row("Unload cleanup model after", self._idle_popups["cleanup_idle_minutes"]),
                cocoa_ui.row("Recent Dictations keeps", self._history.field, cocoa_ui.label("entries", secondary=True)),
            ],
            heading="Memory",
            help="Unload times count from the last dictation. Recent Dictations live in memory only.",
        )

    def _refresh_idle(self) -> None:
        for key, popup in self._idle_popups.items():
            value = _dictation_setting(key)
            items = [(title, f"{minutes:g}") for minutes, title in IDLE_CHOICES]
            selected = idle_popup_key(value)
            if selected not in {k for _t, k in items} and selected != NEVER:
                items.append((f"After {selected} minutes", selected))
            items.append(("Never", NEVER))
            popup.removeAllItems()
            for title, item_key in items:
                popup.addItemWithTitle_(title)
                popup.lastItem().setRepresentedObject_(item_key)
            popup.selectItemAtIndex_(popup.indexOfItemWithRepresentedObject_(selected))

    def _idle_picked(self, key: str, popup) -> None:
        picked = popup.selectedItem().representedObject()
        if picked == NEVER:
            value = NEVER
        else:
            value = float(picked)
            value = int(value) if value == int(value) else value
        settings_store.set_override(key, value, SECTION)

    def _advanced_area(self):
        t = self._targets
        # The picked language is UI state only; each field edits its entry.
        self._filler_language = cocoa_ui.popup([], lambda _s: self._load_fillers(), t, 200)
        self._fillers = ListField(lambda v: self._set_filler_entry("inline_fillers", v), t)
        self._preamble = TextSetting(lambda v: self._set_filler_entry("filler_preambles", v), t, allow_empty=True)
        fillers = cocoa_ui.group(
            [
                cocoa_ui.row("Language", self._filler_language),
                cocoa_ui.row("Inline fillers", self._fillers.view),
                cocoa_ui.row("Preamble", self._preamble.view),
            ],
            heading="Fillers by language",
            help="Fillers are removed wherever they appear in a dictation in that language. "
            "The preamble starts Whisper's prompt so it writes fillers out; with Detect automatically "
            "there is none. Clear both to leave a language alone.",
        )
        return advanced_area([fillers], self._reset_advanced, t)

    @staticmethod
    def _reset_advanced() -> None:
        settings_store.set_override("inline_fillers", None, SECTION)
        settings_store.set_override("filler_preambles", None, SECTION)

    def _filler_code(self) -> str:
        item = self._filler_language.selectedItem()
        return str(item.representedObject()) if item is not None else "en"

    def _set_filler_entry(self, key: str, value) -> None:
        """Save the whole effective `key` map with the picked language's entry
        replaced."""
        entries = per_language(settings_store.effective_config_or_empty(), key)
        entries[self._filler_code()] = value
        settings_store.set_override(key, entries, SECTION)

    def _load_fillers(self) -> None:
        config = settings_store.effective_config_or_empty()
        code = self._filler_code()
        self._fillers.set_values(per_language(config, "inline_fillers").get(code, []))
        self._preamble.set_value(per_language(config, "filler_preambles").get(code, ""))

    def _refresh_filler_languages(self, config: dict) -> None:
        """Rebuild the Language popup (Transcription's languages, then any
        other code either map has), keeping the current pick."""
        current = self._filler_language.selectedItem()
        current = str(current.representedObject()) if current is not None else None
        named = [(code, name) for code, name in LANGUAGES if code != settings_store.AUTO_LANGUAGE]
        known = {code for code, _name in named}
        extra = set(per_language(config, "inline_fillers")) | set(per_language(config, "filler_preambles"))
        self._filler_language.removeAllItems()
        for code, name in named + [(code, code) for code in sorted(extra - known)]:
            self._filler_language.addItemWithTitle_(name)
            self._filler_language.lastItem().setRepresentedObject_(code)
        codes = known | extra
        if current not in codes:
            language = str(config.get("language") or "").lower()
            current = language if language in codes else "en"
        self._filler_language.selectItemAtIndex_(self._filler_language.indexOfItemWithRepresentedObject_(current))

    def _swatch_row(self, title: str, key: str):
        swatches = []
        for color_id in COLOR_IDS:
            swatch = _Swatch.alloc().initWithColorId_onPick_(color_id, lambda c, k=key: self._settings.set(**{k: c}))
            swatches.append(swatch)
        self._swatches[key] = swatches
        return cocoa_ui.row(title, cocoa_ui.stack(swatches, vertical=False, spacing=6))

    def _preview(self):
        """A recording, a transcribing and a toast pill, built like the real one."""
        views = []
        for mode in ("recording", "transcribing", "text"):
            pill = Pill(self._settings)
            if mode == "recording":
                width = pill.show_recording()
                pill.set_level(0.55)
            elif mode == "transcribing":
                width = pill.show_transcribing()
            else:
                width = pill.show_text("Hold to talk: ⌃⌥K")
            pill.layout(width)
            view = pill.view
            view.setAutoresizingMask_(AppKit.NSViewNotSizable)
            view.setTranslatesAutoresizingMaskIntoConstraints_(False)
            view.widthAnchor().constraintEqualToConstant_(width).setActive_(True)
            view.heightAnchor().constraintEqualToConstant_(HEIGHT).setActive_(True)
            self._pills.append((pill, mode))
            views.append(view)
        # Stacked, not side by side: three pills in a row (~470 pt) would set
        # the Settings window's minimum width.
        strip = cocoa_ui.stack(views, spacing=8)
        strip.setAlignment_(AppKit.NSLayoutAttributeTrailing)
        title = cocoa_ui.label("Preview", secondary=True)
        row = cocoa_ui.row(title, strip)
        title.setContentCompressionResistancePriority_forOrientation_(
            AppKit.NSLayoutPriorityRequired, AppKit.NSLayoutConstraintOrientationHorizontal
        )
        return row

    # --- shown / hidden ------------------------------------------------------

    def did_show(self) -> None:
        self._bindings.add_listener(self._refresh)
        self._settings.add_listener(self._refresh_pill)
        self._status.add_listener(self._refresh_models)
        settings_store.add_listener(self._refresh)
        self._refresh()
        self._status.rescan()

    def did_hide(self) -> None:
        self._bindings.remove_listener(self._refresh)
        self._bindings.cancel()
        self._settings.remove_listener(self._refresh_pill)
        self._status.remove_listener(self._refresh_models)
        settings_store.remove_listener(self._refresh)

    # --- refreshing ----------------------------------------------------------

    def _refresh(self) -> None:
        config = settings_store.effective_config_or_empty()
        set_on(self._switch, hotkey_dictation_enabled(config))
        capturing = self._bindings.capturing_role
        for role, value in self._values.items():
            if role == capturing:
                value.setStringValue_(CAPTURE_TEXT)
                value.setTextColor_(AppKit.NSColor.controlAccentColor())
            else:
                value.setStringValue_(display_binding(self._bindings.binding(role)))
                value.setTextColor_(AppKit.NSColor.secondaryLabelColor())
        if self._clear is not None:
            self._clear.setEnabled_(self._bindings.binding("add_selection_hotkey") is not None)
        self._vocabs.rebuild()
        set_on(self._cleanup, bool(_dictation_setting("cleanup")))
        set_on(self._context, bool(_dictation_setting("app_context")))
        set_on(self._overlay, bool(_dictation("overlay", True)))
        self._refresh_idle()
        self._history.set_value(_dictation_setting("history_size"))
        self._refresh_filler_languages(config)
        self._load_fillers()
        self._refresh_pill()
        self._refresh_models()

    def _refresh_models(self) -> None:
        for row in self._pickers:
            row.refresh()

    def _refresh_pill(self) -> None:
        s = self._settings
        set_on(self._glow, s.message_glow)
        self._glow_holder.setHidden_(not s.message_glow)
        self._glow_line.setHidden_(not s.message_glow)
        for key, swatches in self._swatches.items():
            for swatch in swatches:
                swatch.setSelected_(swatch._color_id == getattr(s, key))
                swatch.setNeedsDisplay_(True)
        for pill, _mode in self._pills:
            pill.restyle()

    # --- actions -------------------------------------------------------------

    def _reset_hotkeys(self) -> None:
        set_hotkey_dictation(None)
        self._bindings.reset()
        self._refresh()
