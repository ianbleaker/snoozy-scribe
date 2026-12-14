"""snoozy_scribe.feather: colourway recolouring of the shipped Native shapes."""

import re

from snoozy_scribe import feather


def _stops(svg):
    return re.findall(r'stop-color="([^"]*)"', svg)


def test_recolour_sets_gradient_and_ink():
    svg = feather.svg_path(3).read_text()
    out = feather.recolour(svg, "ocean")
    assert _stops(out) == ["#33b0ea", "#4b44d6"]
    assert 'stroke="#4b44d6"' in out
    assert "#000000" not in out


def test_native_is_unchanged():
    svg = feather.svg_path("menubar").read_text()
    assert feather.recolour(svg, "native") == svg


def test_every_shape_has_one_gradient():
    for name in ("menubar", "app", *range(feather.FRAMES)):
        assert _stops(feather.svg_path(name).read_text()) == ["#000000", "#000000"], name
