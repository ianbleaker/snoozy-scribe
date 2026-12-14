"""The status item's feather: the idle glyph, or the quill writing while a
model is busy (see DictateApp._refresh_glyph).

The colourway comes from the status button's effective appearance, which
follows the menu bar and wallpaper rather than the app's Theme, and is
re-picked when that changes or the Appearance settings do. The writing loop
swaps the button's image from a 12 fps timer that runs only while writing;
with Reduce motion on it shows one still frame. The idle glyph is centred on
the frames' 20 pt canvas so the item keeps its width. Main thread only.
"""

from __future__ import annotations

import AppKit
import objc

from snoozy_scribe import cocoa_ui, feather
from snoozy_scribe.dictation.appearance import AppearanceSettings


class _AppearanceObserver(AppKit.NSObject):
    """KVO on a view's effectiveAppearance; calls `fn()`."""

    def initWithFn_(self, fn):
        self = objc.super(_AppearanceObserver, self).init()
        if self is None:
            return None
        self._fn = fn
        return self

    def observeValueForKeyPath_ofObject_change_context_(self, _path, _obj, _change, _context):
        self._fn()


class MenuBarGlyph:
    def __init__(self, appearance: AppearanceSettings) -> None:
        self._appearance = appearance
        self._button = None
        self._observer = None
        self._writing = False
        self._frame = 0
        self._timer = cocoa_ui.Repeater(1 / feather.FPS, self._tick)
        appearance.add_listener(self._render)

    def attach(self, status_item) -> None:
        """Take over `status_item`'s button: no title, the feather image."""
        self._button = status_item.button()
        self._button.setTitle_("")
        self._button.setImagePosition_(AppKit.NSImageOnly)
        self._observer = _AppearanceObserver.alloc().initWithFn_(self._render)
        self._button.addObserver_forKeyPath_options_context_(self._observer, "effectiveAppearance", 0, None)
        self._render()

    def set_writing(self, writing: bool) -> None:
        if writing == self._writing:
            return
        self._writing = writing
        self._frame = 0
        if writing and not feather.reduce_motion():
            self._timer.start()
        else:
            self._timer.stop()
        self._render()

    def _tick(self) -> None:
        self._frame = (self._frame + 1) % feather.FRAMES
        self._render()

    def _render(self) -> None:
        if self._button is None:
            return
        a = self._appearance
        colourway = feather.for_appearance(self._button.effectiveAppearance(), a.icon_light, a.icon_dark)
        if not self._writing:
            image = feather.glyph(colourway, padded=True)
        elif self._timer.is_running():
            image = feather.frame(self._frame, colourway)
        else:
            image = feather.frame(feather.STILL_FRAME, colourway)
        self._button.setImage_(image)
