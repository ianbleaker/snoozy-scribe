"""The feather mark: the menu-bar glyph, its writing animation and the
in-app mark, in seven colourways.

Only Native's shapes ship (icons/feather/): black gradients that every
other colourway recolours at load. A colourway is a gradient from top-left
to bottom-right; the writing frames' ink takes its end colour. Native loads
as a template image (only alpha matters) so macOS tints it like its own
menu-bar items; for an in-app mark draw it in labelColor.

- menubar.svg: the glyph, 18 pt. Use it for anything 24 pt or smaller.
- app.svg: the detailed mark on a 512 canvas, for anything larger.
- writing/frame-00…29.svg: the quill writing, 20 pt, a 30-frame loop at
  12 fps. Reduced motion shows STILL_FRAME.

The bundle icon (Assets.xcassets/AppIcon) is Lilac, rendered from app.svg.
"""

from __future__ import annotations

import functools
import re
from pathlib import Path

ICON_DIR = Path(__file__).resolve().parent / "icons" / "feather"

# id -> (name, gradient start, gradient end).
COLOURWAYS = {
    "native": ("Native", "#000000", "#000000"),
    "lilac": ("Lilac", "#e6a8ff", "#9a45cc"),
    "ocean": ("Ocean", "#33b0ea", "#4b44d6"),
    "mint": ("Mint", "#5fe3bd", "#12958a"),
    "sunset": ("Sunset", "#ffb648", "#ec4f7c"),
    "rose": ("Rose", "#ff9cc4", "#d42d68"),
    "amber": ("Amber", "#ffd24a", "#e3780f"),
}
COLOURWAY_IDS = tuple(COLOURWAYS)
DEFAULT_COLOURWAY = "native"

FRAMES = 30
FPS = 12
STILL_FRAME = 16
GLYPH_PT = 18
WRITING_PT = 20

_STOP = re.compile(r'stop-color="#000000"')
_INK = 'stroke="#000000"'


def recolour(svg: str, colourway: str) -> str:
    """Native's SVG text in `colourway`: the gradient's first stop takes
    the start colour, the second (and the ink) the end colour."""
    _name, start, end = COLOURWAYS[colourway]
    stops = iter((start, end))
    svg = _STOP.sub(lambda _m: f'stop-color="{next(stops, end)}"', svg)
    return svg.replace(_INK, f'stroke="{end}"')


def svg_path(name: str) -> Path:
    """`name`: "menubar", "app" or a frame number."""
    if isinstance(name, int):
        return ICON_DIR / "writing" / f"frame-{name:02d}.svg"
    return ICON_DIR / f"{name}.svg"


@functools.cache
def _image(name, colourway: str):
    import AppKit
    import Foundation

    data = recolour(svg_path(name).read_text(encoding="utf-8"), colourway).encode()
    image = AppKit.NSImage.alloc().initWithData_(Foundation.NSData.dataWithBytes_length_(data, len(data)))
    image.setTemplate_(colourway == "native")
    image.setAccessibilityDescription_("snoozy-scribe")
    return image


@functools.cache
def _padded(name, colourway: str, size: float):
    """`name`'s image centred on a size × size canvas, so the status item
    keeps one width between the 18 pt glyph and the 20 pt frames."""
    import AppKit

    inner = _image(name, colourway)
    w, h = inner.size().width, inner.size().height

    def draw(rect):
        inner.drawInRect_(AppKit.NSMakeRect((size - w) / 2, (size - h) / 2, w, h))
        return True

    image = AppKit.NSImage.imageWithSize_flipped_drawingHandler_(AppKit.NSMakeSize(size, size), False, draw)
    image.setTemplate_(colourway == "native")
    image.setAccessibilityDescription_(inner.accessibilityDescription())
    return image


def glyph(colourway: str, padded: bool = False):
    """The 18 pt menu-bar glyph; `padded` centres it on the 20 pt frame canvas."""
    return _padded("menubar", colourway, WRITING_PT) if padded else _image("menubar", colourway)


def frame(index: int, colourway: str):
    """Writing frame `index` (0…FRAMES-1), 20 pt."""
    return _image(index % FRAMES, colourway)


def mark(colourway: str):
    """The detailed mark (512 pt canvas; scale it down)."""
    return _image("app", colourway)


def for_appearance(appearance, light: str, dark: str) -> str:
    """The colourway for an NSAppearance: `dark` under a dark one."""
    import AppKit

    best = appearance.bestMatchFromAppearancesWithNames_([AppKit.NSAppearanceNameAqua, AppKit.NSAppearanceNameDarkAqua])
    return dark if best == AppKit.NSAppearanceNameDarkAqua else light


def reduce_motion() -> bool:
    import AppKit

    return bool(AppKit.NSWorkspace.sharedWorkspace().accessibilityDisplayShouldReduceMotion())
