"""Microphone and Accessibility: status and prompts.

Settings › General › Permissions (settings_sections/permissions.py) shows them.

No Input Monitoring: the hotkey tap is an active tap, which macOS gates on
Accessibility. Input Monitoring only covers listen-only taps.

The status/request functions are safe from any thread. The prompts only
appear while a permission is undetermined; after a denial the request calls
do nothing, so the section falls back to opening System Settings.
"""

from __future__ import annotations

import functools
import logging
import threading

import AppKit
import ApplicationServices
import objc
from PyObjCTools.AppHelper import callAfter

from snoozy_scribe import identity

log = logging.getLogger(__name__)


_capture_lock = threading.Lock()


def _capture_device():
    """AVCaptureDevice, loaded on first use: the bundle load is most of
    this module's import time otherwise. Locked, since status() runs from
    any thread."""
    with _capture_lock:
        return _load_capture_device()


@functools.cache
def _load_capture_device():
    """Load AVFoundation and register the completion block's signature.

    It comes straight from the system framework: the
    pyobjc-framework-AVFoundation wrapper (plus CoreMedia and CoreAudio) would
    only add the block signature below, which is registered by hand instead.
    """
    objc.loadBundle("AVFoundation", {}, bundle_path="/System/Library/Frameworks/AVFoundation.framework")
    device = objc.lookUpClass("AVCaptureDevice")
    objc.registerMetaDataForSelector(
        b"AVCaptureDevice",
        b"requestAccessForMediaType:completionHandler:",
        {"arguments": {3: {"callable": {"retval": {"type": b"v"}, "arguments": {0: {"type": b"^v"}, 1: {"type": b"Z"}}}}}},
    )
    return device


MIC_MEDIA_TYPE = "soun"  # AVMediaTypeAudio

PERMISSIONS = ("microphone", "accessibility")

_SETTINGS_PANES = {
    "microphone": "Privacy_Microphone",
    "accessibility": "Privacy_Accessibility",
}


def status(name: str) -> str:
    """"granted", "undetermined" or "denied".

    Accessibility can't tell denied from undetermined, so it only ever
    reports "granted" or "undetermined".
    """
    if name == "microphone":
        value = _capture_device().authorizationStatusForMediaType_(MIC_MEDIA_TYPE)
        return {3: "granted", 0: "undetermined"}.get(value, "denied")
    if name == "accessibility":
        return "granted" if ApplicationServices.AXIsProcessTrusted() else "undetermined"
    raise ValueError(f"unknown permission {name!r}")


def all_granted() -> bool:
    return all(status(name) == "granted" for name in PERMISSIONS)


def request(name: str, on_done) -> None:
    """Show the system prompt for `name`; `on_done()` runs on the main thread after."""
    if name == "microphone":

        def handler(granted):
            log.info("microphone authorization: granted=%s", bool(granted))
            callAfter(on_done)

        _capture_device().requestAccessForMediaType_completionHandler_(MIC_MEDIA_TYPE, handler)
        return
    if name == "accessibility":
        ApplicationServices.AXIsProcessTrustedWithOptions({ApplicationServices.kAXTrustedCheckOptionPrompt: True})
    else:
        raise ValueError(f"unknown permission {name!r}")
    on_done()


def open_settings(name: str) -> None:
    url = f"x-apple.systempreferences:com.apple.preference.security?{_SETTINGS_PANES[name]}"
    AppKit.NSWorkspace.sharedWorkspace().openURL_(AppKit.NSURL.URLWithString_(url))


def running_as_bundle() -> bool:
    """True inside the dev or release app; False for a terminal run, whose grants belong to Python."""
    return AppKit.NSBundle.mainBundle().bundleIdentifier() in identity.BUNDLE_IDS

