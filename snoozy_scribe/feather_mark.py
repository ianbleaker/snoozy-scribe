"""The feather as an in-app mark: an image view that shows the colourway for
its own effective appearance (its window's, or a forced one such as the
Appearance preview's) and follows the Appearance settings. Native draws in
labelColor. Main thread only.
"""

from __future__ import annotations

from collections.abc import Callable

import AppKit
import objc

from snoozy_scribe import feather


class MarkView(AppKit.NSImageView):
    """`image_for(colourway)` gives the image (feather.glyph for 24 pt or
    less, feather.mark above); `size` is its side in points."""

    def initWithAppearance_size_imageFor_(self, appearance, size, image_for: Callable):
        self = objc.super(MarkView, self).init()
        if self is None:
            return None
        self._appearance = appearance
        self._image_for = image_for
        self.setImageScaling_(AppKit.NSImageScaleProportionallyUpOrDown)
        self.setContentTintColor_(AppKit.NSColor.labelColor())
        self.setTranslatesAutoresizingMaskIntoConstraints_(False)
        self.widthAnchor().constraintEqualToConstant_(size).setActive_(True)
        self.heightAnchor().constraintEqualToConstant_(size).setActive_(True)
        appearance.add_listener(self.refresh)
        self.refresh()
        return self

    def refresh(self) -> None:
        a = self._appearance
        self.setImage_(self._image_for(feather.for_appearance(self.effectiveAppearance(), a.icon_light, a.icon_dark)))

    def viewDidChangeEffectiveAppearance(self):
        objc.super(MarkView, self).viewDidChangeEffectiveAppearance()
        self.refresh()
