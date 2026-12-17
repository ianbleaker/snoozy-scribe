"""Settings › Appearance: theme, toast position, the menu-bar icon, loading
notices and the dictation pill's colours.

Theme, toast position, icon and pill colours write through
AppearanceSettings, whose listeners restyle the app, the icon previews and
the preview pills. Loading notices are Settings overrides (settings_store)
under `notifications`. Main thread only.
"""

from __future__ import annotations

import AppKit

from snoozy_scribe import cocoa_ui, feather, settings_store
from snoozy_scribe.config import setting
from snoozy_scribe.dictation import appearance as appearance_mod
from snoozy_scribe.dictation.appearance import COLOR_IDS, THEMES, TOAST_POSITIONS, AppearanceSettings
from snoozy_scribe.dictation.overlay import HEIGHT, Pill
from snoozy_scribe.feather_mark import MarkView
from snoozy_scribe.settings_sections.controls import set_on, switch

THEME_LABELS = {"system": "System", "light": "Light", "dark": "Dark"}
TOAST_POSITION_LABELS = {
    "top_right": "Top right",
    "top_left": "Top left",
    "bottom_right": "Bottom right",
    "bottom_left": "Bottom left",
}
# Loading-notice switches: notifications.loading_<kind> in config.yaml.
NOTICE_LABELS = {
    "chat": "Chat",
    "stt": "Speech to text",
    "tts": "Text to speech",
    "dictation": "Dictation",
    "preload": "Dictation preload on wake or unlock",
}


def _paint_colourway(colourway: str, oval) -> None:
    """A swatch: the colourway's gradient, top-left to bottom-right; Native
    in labelColor, as macOS tints it."""
    _name, start, end = feather.COLOURWAYS[colourway]
    if colourway == "native":
        AppKit.NSColor.labelColor().setFill()
        oval.fill()
        return
    colours = [
        AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(*(int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)), 1)
        for h in (start, end)
    ]
    AppKit.NSGradient.alloc().initWithStartingColor_endingColor_(*colours).drawInBezierPath_angle_(oval, -45)


class AppearanceSection:
    title = "Appearance"
    symbol = "circle.lefthalf.filled"

    def __init__(self, appearance: AppearanceSettings) -> None:
        self._appearance = appearance
        self._targets: list = []
        self._swatches: dict[str, list[cocoa_ui.Swatch]] = {}
        self._pills: list[tuple[Pill, str]] = []

    # --- build ---------------------------------------------------------------

    def build(self):
        column = cocoa_ui.stack(
            [self._look_group(), self._notices_group(), self._pill_group()],
            spacing=cocoa_ui.SECTION_SPACING,
            fill=True,
        )
        self._refresh()
        return column

    def _look_group(self):
        t = self._targets
        self._theme = AppKit.NSSegmentedControl.segmentedControlWithLabels_trackingMode_target_action_(
            [THEME_LABELS[th] for th in THEMES], AppKit.NSSegmentSwitchTrackingSelectOne, None, None
        )
        theme_target = cocoa_ui.ActionTarget(
            lambda _s: self._appearance.set(theme=THEMES[self._theme.selectedSegment()])
        )
        t.append(theme_target)
        self._theme.setTarget_(theme_target)
        self._theme.setAction_("perform:")
        self._toast_position = cocoa_ui.popup(
            [(TOAST_POSITION_LABELS[p], p) for p in TOAST_POSITIONS],
            lambda _s: self._appearance.set(toast_position=TOAST_POSITIONS[self._toast_position.indexOfSelectedItem()]),
            t,
            160,
        )
        self._icon_swatches = {}
        icon_rows = []
        for key, title in (("icon_light", "Icon in Light mode"), ("icon_dark", "Icon in Dark mode")):
            row, self._icon_swatches[key] = cocoa_ui.swatches(
                [(c, feather.COLOURWAYS[c][0]) for c in feather.COLOURWAY_IDS],
                _paint_colourway,
                lambda c, k=key: self._appearance.set(**{k: c}),
            )
            icon_rows.append(cocoa_ui.row(title, row))
        return cocoa_ui.group(
            [
                cocoa_ui.row("Theme", self._theme),
                cocoa_ui.row("Toast position", self._toast_position),
                *icon_rows,
                self._icon_preview(),
            ],
            heading="Appearance",
            help="Glass follows your Mac's own settings (System Settings › Appearance and Accessibility). "
            "The menu bar picks the icon by its own appearance, which follows your wallpaper; Native "
            "matches the system's menu-bar icons.",
        )

    def _notices_group(self):
        t = self._targets
        self._notices = {
            kind: switch(lambda on, k=kind: settings_store.set_override(f"loading_{k}", on, "notifications"), t)
            for kind in NOTICE_LABELS
        }
        return cocoa_ui.group(
            [cocoa_ui.row(NOTICE_LABELS[kind], control) for kind, control in self._notices.items()],
            heading="Loading notices",
            help="Shown while a model loads after being unloaded.",
        )

    def _icon_preview(self):
        """A light and a dark menu-bar strip, each with the idle feather and
        the quill writing (still)."""
        chips = []
        for name, white in ((AppKit.NSAppearanceNameAqua, 0.95), (AppKit.NSAppearanceNameDarkAqua, 0.17)):
            marks = [
                MarkView.alloc().initWithAppearance_size_imageFor_(self._appearance, size, image_for)
                for size, image_for in (
                    (feather.GLYPH_PT, feather.glyph),
                    (feather.WRITING_PT, lambda c: feather.frame(feather.STILL_FRAME, c)),
                )
            ]
            chip = cocoa_ui.stack(marks, vertical=False, spacing=10)
            chip.setEdgeInsets_(AppKit.NSEdgeInsets(3, 10, 3, 10))
            chip.setAppearance_(AppKit.NSAppearance.appearanceNamed_(name))
            chip.setWantsLayer_(True)
            chip.layer().setCornerRadius_(6)
            chip.layer().setBackgroundColor_(AppKit.NSColor.colorWithWhite_alpha_(white, 1).CGColor())
            chips.append(chip)
        title = cocoa_ui.label("Preview", secondary=True)
        return cocoa_ui.row(title, cocoa_ui.stack(chips, vertical=False, spacing=8))

    def _pill_group(self):
        s = self._appearance
        t = self._targets
        self._glow = switch(lambda on: s.set(message_glow=on), t)
        self._glow_row = self._swatch_row("Message glow colour", "message_glow_color")
        rows = [
            self._swatch_row("Recording", "recording_color"),
            self._swatch_row("Transcribing", "transcribing_color"),
            cocoa_ui.row("Glow on messages", self._glow),
            self._glow_row,
            self._preview(),
        ]
        group = cocoa_ui.group(
            rows,
            heading="Dictation pill",
            help="Messages appear at the toast position set above. Show or hide the pill in Dictation.",
        )
        # The glow colour row's separator hides with it.
        self._glow_holder = self._glow_row.superview()
        siblings = list(self._glow_holder.superview().arrangedSubviews())
        self._glow_line = siblings[siblings.index(self._glow_holder) - 1]
        return group

    def _swatch_row(self, title: str, key: str):
        def paint(color_id, oval):
            appearance_mod.color(color_id).setFill()
            oval.fill()

        choices = [(c, "Accent" if c == "accent" else c.capitalize()) for c in COLOR_IDS]
        row, self._swatches[key] = cocoa_ui.swatches(choices, paint, lambda c: self._appearance.set(**{key: c}))
        return cocoa_ui.row(title, row)

    def _preview(self):
        """A recording, a transcribing and a toast pill, built like the real one."""
        views = []
        for mode in ("recording", "transcribing", "text"):
            pill = Pill(self._appearance)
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
        self._appearance.add_listener(self._refresh_look)
        self._refresh()

    def did_hide(self) -> None:
        self._appearance.remove_listener(self._refresh_look)

    # --- refreshing ----------------------------------------------------------

    def _refresh(self) -> None:
        config = settings_store.effective_config_or_empty()
        for kind, control in self._notices.items():
            set_on(control, bool(setting(config, f"loading_{kind}", "notifications")))
        self._refresh_look()

    def _refresh_look(self) -> None:
        s = self._appearance
        self._theme.setSelectedSegment_(THEMES.index(s.theme))
        self._toast_position.selectItemAtIndex_(TOAST_POSITIONS.index(s.toast_position))
        for key, views in self._icon_swatches.items():
            cocoa_ui.select_swatch(views, getattr(s, key))
        set_on(self._glow, s.message_glow)
        self._glow_holder.setHidden_(not s.message_glow)
        self._glow_line.setHidden_(not s.message_glow)
        for key, swatches in self._swatches.items():
            cocoa_ui.select_swatch(swatches, getattr(s, key))
        for pill, _mode in self._pills:
            pill.restyle()
