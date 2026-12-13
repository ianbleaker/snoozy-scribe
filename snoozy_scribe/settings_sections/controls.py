"""Small controls shared by the Dictation and Transcription sections.

Each keeps its ActionTarget/delegate in the caller's `targets` list, like
cocoa_ui's buttons. Main thread only.
"""

from __future__ import annotations

from collections.abc import Callable

import AppKit

from snoozy_scribe import cocoa_ui
from snoozy_scribe.settings_sections.model_picker import set_warning, warning_line
from snoozy_scribe.vocabulary import list_vocabularies

ON = AppKit.NSControlStateValueOn
OFF = AppKit.NSControlStateValueOff


def switch(fn: Callable[[bool], None], targets: list) -> AppKit.NSSwitch:
    """An NSSwitch calling `fn(on)`."""
    control = AppKit.NSSwitch.alloc().init()
    target = cocoa_ui.ActionTarget(lambda _s: fn(control.state() == ON))
    targets.append(target)
    control.setTarget_(target)
    control.setAction_("perform:")
    return control


def set_on(control, on: bool) -> None:
    control.setState_(ON if on else OFF)


class NumberField:
    """A short text field holding a number in [minimum, maximum].

    `on_commit(value)` runs when editing ends with a valid number; anything
    else reverts to the last good value. With `parse(text)` the field may be
    empty: `parse` returns the value (None for empty) or raises ValueError,
    replacing the range check, and `on_commit(None)` clears it.
    """

    def __init__(
        self,
        on_commit: Callable[[float | int], None],
        targets: list,
        *,
        minimum: float,
        maximum: float,
        integer: bool = True,
        width: float = 64,
        parse: Callable[[str], float | int | None] | None = None,
    ) -> None:
        self._on_commit = on_commit
        self._parse = parse
        self._min = minimum
        self._max = maximum
        self._integer = integer
        self._value: float | int | None = None
        self.field = cocoa_ui.text_field()
        self.field.setAlignment_(AppKit.NSTextAlignmentRight)
        self.field.setTranslatesAutoresizingMaskIntoConstraints_(False)
        self.field.widthAnchor().constraintEqualToConstant_(width).setActive_(True)
        target = cocoa_ui.ActionTarget(lambda _s: self._commit())
        targets.append(target)
        self.field.setTarget_(target)
        self.field.setAction_("perform:")
        # The action fires on Return and on losing focus after an edit.
        self.field.cell().setSendsActionOnEndEditing_(True)

    def set_value(self, value) -> None:
        try:
            number = int(value) if self._integer else float(value)
        except (TypeError, ValueError):
            number = None
        self._value = number
        self.field.setStringValue_("" if number is None else f"{number:g}" if not self._integer else str(number))

    def _commit(self) -> None:
        text = self.field.stringValue().strip()
        if self._parse is not None:
            try:
                number = self._parse(text)
            except ValueError:
                self.set_value(self._value)
                return
            previous = self._value
            self.set_value(number)
            if number != previous:
                self._on_commit(number)
            return
        try:
            number = int(text) if self._integer else float(text)
        except ValueError:
            number = None
        if number is None or not self._min <= number <= self._max:
            self.set_value(self._value)
            return
        if number != self._value:
            self._value = number
            self._on_commit(number)


class TextSetting:
    """A text field committed when editing ends. An empty value (unless
    `allow_empty`, which commits `""`), or one `validate` rejects (an inline
    warning under it, cleared on the next edit), reverts to the last good
    value. `view` holds both."""

    def __init__(
        self,
        on_commit: Callable[[str], None],
        targets: list,
        validate=None,
        width: float = 260,
        *,
        allow_empty: bool = False,
    ) -> None:
        self._on_commit = on_commit
        self._validate = validate
        self._allow_empty = allow_empty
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
            if not self._allow_empty:
                self.set_value(self._value)
                return
            text = ""
            if text == self._value:
                self.set_value(self._value)
                return
        error = self._validate(text) if self._validate is not None else None
        if error:
            self.set_value(self._value)
            set_warning(self._warning, self._warning_text, error)
            return
        self._value = text
        self._on_commit(text)


def parse_lines(text: str) -> list[str]:
    """One entry per line: each stripped, empty lines dropped, order and
    duplicates kept."""
    return [line.strip() for line in text.splitlines() if line.strip()]


class ListField:
    """A small bordered text area holding a list, one entry per line.

    `on_commit(values)` runs when editing ends with a changed list; an empty
    area commits `[]`. `validate(values)` may return an error string, which
    is shown as an inline warning under the area, cleared on the next edit,
    and reverts to the last good values.
    """

    def __init__(
        self,
        on_commit: Callable[[list[str]], None],
        targets: list,
        *,
        min_height: float = 72,
        width: float = 260,
        validate: Callable[[list[str]], str | None] | None = None,
    ) -> None:
        self._on_commit = on_commit
        self._validate = validate
        self._values: list[str] = []
        text = AppKit.NSTextView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, width, min_height))
        text.setRichText_(False)
        text.setFont_(AppKit.NSFont.systemFontOfSize_(13))
        # Entries can be regexes: no smart quotes, dashes or replacements.
        text.setAutomaticQuoteSubstitutionEnabled_(False)
        text.setAutomaticDashSubstitutionEnabled_(False)
        text.setAutomaticTextReplacementEnabled_(False)
        text.setAutomaticSpellingCorrectionEnabled_(False)
        text.setMinSize_((0, min_height))
        text.setMaxSize_((1e7, 1e7))
        text.setVerticallyResizable_(True)
        text.setHorizontallyResizable_(False)
        text.setAutoresizingMask_(AppKit.NSViewWidthSizable)
        text.textContainer().setWidthTracksTextView_(True)
        self._warning, self._warning_text = warning_line()
        self._warning_text.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        self._warning_text.setMaximumNumberOfLines_(0)
        self._warning_text.setPreferredMaxLayoutWidth_(width - 16)
        delegate = cocoa_ui.Delegate(
            text_changed=lambda _n: set_warning(self._warning, self._warning_text, None),
            text_did_end=lambda _n: self._commit(),
        )
        targets.append(delegate)
        text.setDelegate_(delegate)
        self.text = text
        self.view = cocoa_ui.stack([cocoa_ui.scroll_view(text, min_height, width), self._warning], spacing=4)

    def set_values(self, values) -> None:
        self._values = [str(v) for v in values] if isinstance(values, list) else []
        self.text.setString_("\n".join(self._values))

    def _commit(self) -> None:
        values = parse_lines(self.text.string())
        if values == self._values:
            return
        error = self._validate(values) if self._validate is not None else None
        if error:
            self.set_values(self._values)
            set_warning(self._warning, self._warning_text, error)
            return
        self._values = values
        self._on_commit(values)


def advanced_area(groups: list, on_reset: Callable[[], None], targets: list):
    """A section's Advanced disclosure (docs/visual-language.md): `groups`,
    then a trailing "Reset to defaults" that confirms before `on_reset()`."""

    def reset(_sender) -> None:
        if cocoa_ui.ask_yes_no(
            "Reset the Advanced settings?",
            "Every option under Advanced in this section goes back to its default.",
            yes_title="Reset",
            no_title="Cancel",
            destructive=True,
        ):
            on_reset()

    reset_row = cocoa_ui.row("", cocoa_ui.button("Reset to defaults", reset, targets))
    content = cocoa_ui.stack([*groups, reset_row], spacing=cocoa_ui.SECTION_SPACING, fill=True)
    return cocoa_ui.disclosure("Advanced", content, targets)


class VocabularyChecklist:
    """One checkbox per vocabulary file; rebuilt by `rebuild()`.

    `selected()` returns the ticked names and `set_selected(name, on)` saves
    one. With no vocabularies it shows a note and, when given, a button
    running `on_empty`.
    """

    def __init__(
        self,
        selected: Callable[[], list[str]],
        set_selected: Callable[[str, bool], None],
        targets: list,
        on_empty: Callable[[], None] | None = None,
    ) -> None:
        self._selected = selected
        self._set_selected = set_selected
        self._targets = targets
        self._on_empty = on_empty
        self.view = cocoa_ui.stack([], spacing=6)
        self._names: list[str] | None = None
        self._boxes: dict[str, AppKit.NSButton] = {}

    def rebuild(self) -> None:
        names = list_vocabularies()
        if names != self._names:
            self._names = names
            for view in list(self.view.arrangedSubviews()):
                self.view.removeArrangedSubview_(view)
                view.removeFromSuperview()
            self._boxes = {}
            if not names:
                parts = [cocoa_ui.label("No vocabularies yet.", secondary=True)]
                if self._on_empty is not None:
                    parts.append(cocoa_ui.button("Open Vocabulary", lambda _s: self._on_empty(), self._targets))
                self.view.addArrangedSubview_(cocoa_ui.stack(parts, vertical=False, spacing=8))
            for name in names:
                box = cocoa_ui.checkbox(name, lambda s, n=name: self._set_selected(n, s.state() == ON), self._targets)
                self._boxes[name] = box
                self.view.addArrangedSubview_(box)
        chosen = set(self._selected())
        for name, box in self._boxes.items():
            set_on(box, name in chosen)
