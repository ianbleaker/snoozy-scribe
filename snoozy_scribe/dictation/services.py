"""The app's macOS Services entries, shown under right-click › Services for
selected text in any app.

Info.plist declares each entry under NSServices (make-app.sh and
packaging/build-release-app.sh); its NSMessage names a method here. A
handler only reads the pasteboard and hands the text on: anything modal
inside it would hang the calling app until the service call times out.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import AppKit
import objc

log = logging.getLogger(__name__)


class ServiceProvider(AppKit.NSObject):
    """`should_be(text)` gets the selection for the "Should Be…" entry."""

    def __new__(cls, should_be: Callable[[str], None]):
        provider = cls.alloc().init()
        provider._should_be = should_be
        return provider

    # NSMessage "shouldBe": AppKit calls shouldBe:userData:error:.
    @objc.typedSelector(b"v@:@@o^@")
    def shouldBe_userData_error_(self, pboard, _user_data, _error):
        text = pboard.stringForType_(AppKit.NSPasteboardTypeString)
        log.info("service: Should Be… with %d characters", len(text or ""))
        if not text or not text.strip():
            return "No text selected."
        self._should_be(" ".join(text.split()))
        return None


def register(provider: ServiceProvider) -> None:
    """Route service calls to `provider`. AppKit holds it weakly, so the
    caller keeps a reference. Main thread; safe before the run loop starts,
    since sharedApplication() is the instance rumps runs later."""
    AppKit.NSApplication.sharedApplication().setServicesProvider_(provider)
    AppKit.NSUpdateDynamicServices()
