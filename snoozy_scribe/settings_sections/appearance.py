"""Settings › Appearance: theme, glass strength and the dictation pill's colours.

Every control writes through AppearanceSettings, whose listeners restyle the
pill, this preview and the Settings sidebar live. Main thread only.
"""

from __future__ import annotations

import AppKit
import objc

from snoozy_scribe import cocoa_ui
from snoozy_scribe.dictation import appearance as appearance_mod
from snoozy_scribe.dictation.appearance import COLOR_IDS, THEMES, AppearanceSettings
from snoozy_scribe.dictation.overlay import HEIGHT, Pill

SWATCH = 22
THEME_LABELS = {"system": "System", "light": "Light", "dark": "Dark"}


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


class AppearanceSection:
    title = "Appearance"
    symbol = "circle.lefthalf.filled"

    def __init__(self, settings: AppearanceSettings) -> None:
        self._settings = settings
        self._targets: list = []
        self._swatches: dict[str, list[_Swatch]] = {}
        self._pills: list[tuple[Pill, str]] = []

    def build(self):
        s = self._settings
        t = self._targets
        self._theme = AppKit.NSSegmentedControl.segmentedControlWithLabels_trackingMode_target_action_(
            [THEME_LABELS[th] for th in THEMES], AppKit.NSSegmentSwitchTrackingSelectOne, None, None
        )
        theme_target = cocoa_ui.ActionTarget(
            lambda _s: s.set(theme=THEMES[self._theme.selectedSegment()])
        )
        t.append(theme_target)
        self._theme.setTarget_(theme_target)
        self._theme.setAction_("perform:")

        self._glass = AppKit.NSSlider.sliderWithValue_minValue_maxValue_target_action_(s.glass, 0, 100, None, None)
        self._glass.setContinuous_(True)
        self._glass.setTranslatesAutoresizingMaskIntoConstraints_(False)
        self._glass.widthAnchor().constraintEqualToConstant_(180).setActive_(True)
        glass_target = cocoa_ui.ActionTarget(lambda _s: s.set(glass=round(self._glass.doubleValue())))
        t.append(glass_target)
        self._glass.setTarget_(glass_target)
        self._glass.setAction_("perform:")
        self._glass_value = cocoa_ui.label("", secondary=True)
        self._glass_value.setFont_(AppKit.NSFont.monospacedDigitSystemFontOfSize_weight_(13, AppKit.NSFontWeightRegular))
        self._glass_value.setAlignment_(AppKit.NSTextAlignmentRight)
        self._glass_value.setTranslatesAutoresizingMaskIntoConstraints_(False)
        self._glass_value.widthAnchor().constraintEqualToConstant_(40).setActive_(True)
        glass_row = cocoa_ui.row(
            "Glass",
            cocoa_ui.label("Solid", size=11, secondary=True),
            self._glass,
            cocoa_ui.label("Clear", size=11, secondary=True),
            self._glass_value,
        )
        look = cocoa_ui.group(
            [cocoa_ui.row("Theme", self._theme), glass_row],
            heading="Appearance",
            help="Applies to the pill, panels and this window's sidebar.",
        )

        self._glow = AppKit.NSSwitch.alloc().init()
        glow_target = cocoa_ui.ActionTarget(lambda _s: s.set(message_glow=bool(self._glow.state())))
        t.append(glow_target)
        self._glow.setTarget_(glow_target)
        self._glow.setAction_("perform:")
        self._glow_row = self._swatch_row("Message glow colour", "message_glow_color")
        pill_rows = [
            self._swatch_row("Recording", "recording_color"),
            self._swatch_row("Transcribing", "transcribing_color"),
            cocoa_ui.row("Glow on messages", self._glow),
            self._glow_row,
            self._preview(),
        ]
        pill = cocoa_ui.group(pill_rows, heading="Dictation pill")
        # The glow colour row's separator hides with it.
        self._glow_holder = self._glow_row.superview()
        rows_column = self._glow_holder.superview()
        siblings = list(rows_column.arrangedSubviews())
        index = siblings.index(self._glow_holder)
        self._glow_line = siblings[index - 1]

        self._refresh()
        return cocoa_ui.stack([look, pill], spacing=20, fill=True)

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
        strip = cocoa_ui.stack(views, vertical=False, spacing=12)
        title = cocoa_ui.label("Preview", secondary=True)
        row = cocoa_ui.row(title, strip)
        title.setContentCompressionResistancePriority_forOrientation_(
            AppKit.NSLayoutPriorityRequired, AppKit.NSLayoutConstraintOrientationHorizontal
        )
        return row

    def did_show(self) -> None:
        self._settings.add_listener(self._refresh)
        self._refresh()

    def did_hide(self) -> None:
        self._settings.remove_listener(self._refresh)

    def _refresh(self) -> None:
        s = self._settings
        self._theme.setSelectedSegment_(THEMES.index(s.theme))
        self._glass.setDoubleValue_(s.glass)
        self._glass_value.setStringValue_(f"{round(s.glass)}%")
        self._glow.setState_(AppKit.NSControlStateValueOn if s.message_glow else AppKit.NSControlStateValueOff)
        self._glow_holder.setHidden_(not s.message_glow)
        self._glow_line.setHidden_(not s.message_glow)
        for key, swatches in self._swatches.items():
            for swatch in swatches:
                swatch.setSelected_(swatch._color_id == getattr(s, key))
                swatch.setNeedsDisplay_(True)
        for pill, _mode in self._pills:
            pill.restyle()
