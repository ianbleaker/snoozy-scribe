"""Render the bundle icon (Lilac feather, app.svg) into the asset catalog's
AppIcon.appiconset. Rerun after changing app.svg or Lilac's colours.

    .venv/bin/python scripts/render_app_icon.py
"""

import json
import sys
from pathlib import Path

import AppKit
import Foundation

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from snoozy_scribe import feather  # noqa: E402

OUT = REPO / "snoozy_scribe" / "defaults" / "Assets.xcassets" / "AppIcon.appiconset"
COLOURWAY = "lilac"


def render(svg: bytes, px: int, path: Path) -> None:
    image = AppKit.NSImage.alloc().initWithData_(Foundation.NSData.dataWithBytes_length_(svg, len(svg)))
    rep = AppKit.NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
        None, px, px, 8, 4, True, False, AppKit.NSDeviceRGBColorSpace, 0, 0
    )
    AppKit.NSGraphicsContext.saveGraphicsState()
    AppKit.NSGraphicsContext.setCurrentContext_(AppKit.NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep))
    image.drawInRect_(AppKit.NSMakeRect(0, 0, px, px))
    AppKit.NSGraphicsContext.restoreGraphicsState()
    path.write_bytes(bytes(rep.representationUsingType_properties_(AppKit.NSBitmapImageFileTypePNG, {})))


def main() -> None:
    svg = feather.recolour(feather.svg_path("app").read_text(), COLOURWAY).encode()
    OUT.mkdir(parents=True, exist_ok=True)
    images = []
    for pt in (16, 32, 128, 256, 512):
        for scale in (1, 2):
            name = f"icon_{pt}x{pt}{'@2x' if scale == 2 else ''}.png"
            render(svg, pt * scale, OUT / name)
            images.append({"idiom": "mac", "size": f"{pt}x{pt}", "scale": f"{scale}x", "filename": name})
    contents = {"images": images, "info": {"author": "xcode", "version": 1}}
    (OUT / "Contents.json").write_text(json.dumps(contents, indent=2) + "\n")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
