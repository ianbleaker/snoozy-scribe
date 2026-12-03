"""The dictation pill and the toasts: glass capsules on their own panels.

The glass is the clear style. `Overlay` is the dictation pill near the
bottom centre of the screen: recording shows a glowing level bar with a
tight centre glow behind it that follows the voice, leaving the rest of the
glass plain; transcribing shows a slow centre glow; neither has text.

`Toasts` is a separate panel for messages, capture prompts and loading
notices, in the screen corner AppearanceSettings.toast_position names (top
right by default, under the menu bar). Both can show at once, so a loading
notice is visible while the user records. A message lasts MESSAGE_SECONDS, a
prompt until the next message, a loading notice until its load ends; a
message or prompt covers a loading notice, which returns when it expires.
Styled per the snoozy design language's snoozy-scribe section; colours come
from AppearanceSettings.

Each panel is borderless, non-activating and ignores the mouse, so it never
takes focus and the paste still lands in the app being dictated into. All
methods must be called on the main thread.
"""

from __future__ import annotations

from collections.abc import Callable

import AppKit
import Quartz
import rumps
from PyObjCTools.AppHelper import callLater

from snoozy_scribe import cocoa_ui
from snoozy_scribe.dictation import appearance as appearance_mod

HEIGHT = 40
RECORDING_WIDTH = 160
TRANSCRIBING_WIDTH = 120
BOTTOM_MARGIN = 90
# Toasts sit this far inside the screen's visible frame (under the menu bar
# at the top).
TOAST_MARGIN = 12
BAR_WIDTH = 96
BAR_HEIGHT = 6
TEXT_PADDING = 20
MESSAGE_SECONDS = 2.5
MAX_MESSAGE_WIDTH = 560
# RMS of normal speech sits around 0.02-0.15; this maps it onto the bar.
LEVEL_GAIN = 8.0
# Recording's centre glow: an ellipse this far past the bar's ends.
LEVEL_GLOW_OVERHANG = 14
# The centre glow's pulse: half a ~1.6 s cycle each way.
PULSE_SECONDS = 0.8
HINT_MARKER = "Esc cancels"


def _reduce_motion() -> bool:
    return bool(AppKit.NSWorkspace.sharedWorkspace().accessibilityDisplayShouldReduceMotion())


def _radial(diameter: float) -> Quartz.CAGradientLayer:
    glow = Quartz.CAGradientLayer.layer()
    glow.setType_(Quartz.kCAGradientLayerRadial)
    glow.setStartPoint_((0.5, 0.5))
    glow.setEndPoint_((1.0, 1.0))
    glow.setBounds_(((0, 0), (diameter, diameter)))
    glow.setOpacity_(0)
    return glow


class Pill:
    """One pill's views, reused by the Appearance section's preview.

    `view` is the glass surface; size it with `layout(width)` after each
    show_*. `restyle()` re-reads the colours.
    """

    def __init__(self, settings) -> None:
        self._settings = settings
        self.view = cocoa_ui.glass_view(HEIGHT / 2, clear=True)
        self.view.setFrame_(AppKit.NSMakeRect(0, 0, RECORDING_WIDTH, HEIGHT))
        self.view.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
        content = cocoa_ui.glass_content(self.view)
        content.setWantsLayer_(True)
        self._content = content
        root = content.layer()
        root.setCornerRadius_(HEIGHT / 2)
        root.setMasksToBounds_(True)

        self._centre = _radial(HEIGHT * 2.4)
        self._track = Quartz.CALayer.layer()
        self._track.setCornerRadius_(BAR_HEIGHT / 2)
        self._bar = Quartz.CALayer.layer()
        self._bar.setCornerRadius_(BAR_HEIGHT / 2)
        self._bar.setAnchorPoint_((0, 0.5))
        self._bar.setShadowOffset_((0, 0))
        self._bar.setShadowRadius_(4)
        self._bar.setShadowOpacity_(0.9)
        for layer in (self._centre, self._track):
            root.addSublayer_(layer)
        self._track.addSublayer_(self._bar)

        self._label = AppKit.NSTextField.labelWithString_("")
        self._label.setAlignment_(AppKit.NSTextAlignmentCenter)
        self._label.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
        content.addSubview_(self._label)

        self.mode: str | None = None
        self._text = ""
        self._level = 0.0
        self.restyle()

    # --- styling -------------------------------------------------------------

    def _cg(self, color) -> object:
        """A CGColor for `color` as it looks in this view's appearance."""
        resolved = []
        self.view.effectiveAppearance().performAsCurrentDrawingAppearance_(
            lambda: resolved.append(color.colorUsingColorSpace_(AppKit.NSColorSpace.sRGBColorSpace()).CGColor())
        )
        return resolved[0]

    def _glow_colors(self, color_id: str) -> list:
        color = appearance_mod.color(color_id)
        return [self._cg(color.colorWithAlphaComponent_(0.85)), self._cg(color.colorWithAlphaComponent_(0.0))]

    def restyle(self) -> None:
        cocoa_ui.retint_glass(self.view)
        s = self._settings
        recording = appearance_mod.color(s.recording_color)
        Quartz.CATransaction.begin()
        Quartz.CATransaction.setDisableActions_(True)
        self._track.setBackgroundColor_(self._cg(AppKit.NSColor.tertiaryLabelColor()))
        self._bar.setBackgroundColor_(self._cg(recording))
        self._bar.setShadowColor_(self._cg(recording))
        centre_id = {"recording": s.recording_color, "transcribing": s.transcribing_color}.get(
            self.mode, s.message_glow_color
        )
        self._centre.setColors_(self._glow_colors(centre_id))
        Quartz.CATransaction.commit()
        if self.mode == "text":
            self._set_text(self._text)
        self._show_centre(self.mode == "transcribing" or (self.mode == "text" and s.message_glow))
        if self.mode == "recording":
            self.set_level(self._level)

    # --- modes ---------------------------------------------------------------

    def show_recording(self) -> float:
        """Switch to recording; returns the pill's width."""
        self.mode = "recording"
        self._label.setHidden_(True)
        self._track.setHidden_(False)
        self.restyle()
        return RECORDING_WIDTH

    def show_transcribing(self) -> float:
        self.mode = "transcribing"
        self._label.setHidden_(True)
        self._track.setHidden_(True)
        self.restyle()
        return TRANSCRIBING_WIDTH

    def show_text(self, text: str) -> float:
        self.mode = "text"
        self._text = text
        self._label.setHidden_(False)
        self._track.setHidden_(True)
        self.restyle()
        width = min(self._label.intrinsicContentSize().width + 4, MAX_MESSAGE_WIDTH - 2 * TEXT_PADDING)
        return width + 2 * TEXT_PADDING

    def _set_text(self, text: str) -> None:
        """Centred text; a trailing "Esc cancels…" hint is smaller and secondary."""
        main, hint = text, ""
        at = text.find(HINT_MARKER)
        if at > 0:
            main, hint = text[:at].rstrip() + " ", text[at:]
        string = AppKit.NSMutableAttributedString.alloc().initWithString_attributes_(
            main,
            {
                AppKit.NSFontAttributeName: AppKit.NSFont.systemFontOfSize_weight_(14, AppKit.NSFontWeightMedium),
                AppKit.NSForegroundColorAttributeName: AppKit.NSColor.labelColor(),
            },
        )
        if hint:
            string.appendAttributedString_(
                AppKit.NSAttributedString.alloc().initWithString_attributes_(
                    hint,
                    {
                        AppKit.NSFontAttributeName: AppKit.NSFont.systemFontOfSize_(12),
                        AppKit.NSForegroundColorAttributeName: AppKit.NSColor.secondaryLabelColor(),
                    },
                )
            )
        self._label.setAttributedStringValue_(string)

    def _show_centre(self, on: bool) -> None:
        self._centre.removeAnimationForKey_("pulse")
        if not on:
            self._centre.setOpacity_(0)
            return
        pulse = self.mode == "transcribing" and not _reduce_motion()
        self._centre.setOpacity_(0.6)
        if pulse:
            animation = Quartz.CABasicAnimation.animationWithKeyPath_("opacity")
            animation.setFromValue_(0.3)
            animation.setToValue_(0.9)
            animation.setDuration_(PULSE_SECONDS)
            animation.setAutoreverses_(True)
            animation.setRepeatCount_(float("inf"))
            animation.setTimingFunction_(
                Quartz.CAMediaTimingFunction.functionWithName_(Quartz.kCAMediaTimingFunctionEaseInEaseOut)
            )
            self._centre.addAnimation_forKey_(animation, "pulse")

    def set_level(self, level: float) -> None:
        """The voice level, 0..1 after gain: bar length and centre glow brightness."""
        self._level = max(0.0, min(1.0, level))
        if self.mode != "recording":
            return
        Quartz.CATransaction.begin()
        Quartz.CATransaction.setDisableActions_(True)
        self._bar.setBounds_(((0, 0), (self._level * BAR_WIDTH, BAR_HEIGHT)))
        self._centre.setOpacity_(self._level)
        Quartz.CATransaction.commit()

    def layout(self, width: float) -> None:
        """Place the layers and label for a pill `width` wide."""
        Quartz.CATransaction.begin()
        Quartz.CATransaction.setDisableActions_(True)
        mid_y = HEIGHT / 2
        if self.mode == "recording":
            # Tight around the bar, so the glass past it stays plain.
            self._centre.setBounds_(((0, 0), (BAR_WIDTH + 2 * LEVEL_GLOW_OVERHANG, HEIGHT)))
        else:
            self._centre.setBounds_(((0, 0), (HEIGHT * 2.4, HEIGHT * 2.4)))
        self._centre.setPosition_((width / 2, mid_y))
        self._track.setFrame_((((width - BAR_WIDTH) / 2, (HEIGHT - BAR_HEIGHT) / 2), (BAR_WIDTH, BAR_HEIGHT)))
        self._bar.setPosition_((0, BAR_HEIGHT / 2))
        Quartz.CATransaction.commit()
        text_height = 20
        self._label.setFrame_(
            AppKit.NSMakeRect(TEXT_PADDING, (HEIGHT - text_height) / 2, width - 2 * TEXT_PADDING, text_height)
        )


def _floating_panel() -> AppKit.NSPanel:
    """A borderless, non-activating, mouse-ignoring panel holding a Pill."""
    # rumps creates NSApplication only in run(); windows need it first.
    AppKit.NSApplication.sharedApplication()
    style = AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel
    panel = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        AppKit.NSMakeRect(0, 0, RECORDING_WIDTH, HEIGHT), style, AppKit.NSBackingStoreBuffered, False
    )
    panel.setLevel_(AppKit.NSFloatingWindowLevel)
    panel.setIgnoresMouseEvents_(True)
    panel.setHidesOnDeactivate_(False)
    panel.setCollectionBehavior_(
        AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
        | AppKit.NSWindowCollectionBehaviorStationary
        | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
    )
    panel.setOpaque_(False)
    panel.setBackgroundColor_(AppKit.NSColor.clearColor())
    # The glass draws its own edge and shadow.
    panel.setHasShadow_(False)
    return panel


class _PillPanel:
    """A floating panel holding one Pill, restyled when appearance changes."""

    def __init__(self, settings) -> None:
        self._settings = settings
        self._panel = _floating_panel()
        self._pill = Pill(settings)
        self._pill.view.setFrame_(self._panel.contentView().bounds())
        self._panel.contentView().addSubview_(self._pill.view)
        settings.add_listener(self._appearance_changed)

    def _appearance_changed(self) -> None:
        self._pill.restyle()

    def _size(self, width: float) -> None:
        self._panel.setContentSize_((width, HEIGHT))
        self._pill.layout(width)


class Overlay(_PillPanel):
    """The dictation pill: recording and transcribing, bottom centre."""

    def __init__(self, level: Callable[[], float], settings) -> None:
        super().__init__(settings)
        self._level = level
        self._timer = rumps.Timer(lambda _t: self._pill.set_level(self._level() * LEVEL_GAIN), 0.05)

    def _place(self) -> None:
        screen = AppKit.NSScreen.mainScreen()
        if screen is None:
            return
        frame = screen.visibleFrame()
        size = self._panel.frame().size
        x = frame.origin.x + (frame.size.width - size.width) / 2
        y = frame.origin.y + BOTTOM_MARGIN
        self._panel.setFrameOrigin_((x, y))

    def show_recording(self) -> None:
        self._size(self._pill.show_recording())
        self._place()
        self._panel.orderFrontRegardless()
        if not self._timer.is_alive():
            self._timer.start()

    def show_transcribing(self) -> None:
        self._timer.stop()
        self._size(self._pill.show_transcribing())
        self._place()
        self._panel.orderFrontRegardless()

    def hide(self) -> None:
        self._timer.stop()
        self._pill.mode = None
        self._panel.orderOut_(None)


class Toasts(_PillPanel):
    """Messages, prompts and loading notices, at the chosen screen corner."""

    def __init__(self, settings) -> None:
        super().__init__(settings)
        # Message expiry via callLater: a rumps.Timer fires as soon as it
        # starts. Bumping the serial cancels a pending expiry.
        self._serial = 0
        # What the panel shows: None (hidden), "message", "prompt" or "loading".
        self._owner: str | None = None
        # Active loads, kind -> text, oldest first.
        self._loads: dict[str, str] = {}

    def _appearance_changed(self) -> None:
        super()._appearance_changed()
        if self._owner is not None:
            self._place()

    def _place(self) -> None:
        screen = AppKit.NSScreen.mainScreen()
        if screen is None:
            return
        frame = screen.visibleFrame()
        size = self._panel.frame().size
        position = self._settings.toast_position
        if position.endswith("left"):
            x = frame.origin.x + TOAST_MARGIN
        else:
            x = frame.origin.x + frame.size.width - size.width - TOAST_MARGIN
        if position.startswith("bottom"):
            y = frame.origin.y + TOAST_MARGIN
        else:
            y = frame.origin.y + frame.size.height - size.height - TOAST_MARGIN
        self._panel.setFrameOrigin_((x, y))

    def _show_text(self, text: str, owner: str) -> None:
        self._serial += 1
        self._owner = owner
        self._size(self._pill.show_text(text))
        self._place()
        self._panel.orderFrontRegardless()

    def _settle(self) -> None:
        """Show the newest active load's text, or hide when there is none."""
        if self._loads:
            self._show_text(next(reversed(self._loads.values())), "loading")
        else:
            self.hide()

    def _message_expired(self, serial: int) -> None:
        if serial == self._serial:
            self._settle()

    def show_message(self, text: str) -> None:
        """Show `text` briefly, like a toast."""
        self._show_text(text, "message")
        callLater(MESSAGE_SECONDS, self._message_expired, self._serial)

    def show_prompt(self, text: str) -> None:
        """Show `text` until the next message or hide(), e.g. while waiting for a key."""
        self._show_text(text, "prompt")

    def show_loading(self, kind: str, text: str) -> None:
        """Show `text` until end_loading(kind); a message or prompt covers it."""
        self._loads.pop(kind, None)
        self._loads[kind] = text
        if self._owner in (None, "loading"):
            self._show_text(text, "loading")

    def end_loading(self, kind: str) -> None:
        if self._loads.pop(kind, None) is not None and self._owner == "loading":
            self._settle()

    def hide(self) -> None:
        self._serial += 1
        self._owner = None
        self._pill.mode = None
        self._panel.orderOut_(None)
