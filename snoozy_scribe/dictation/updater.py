"""Sparkle 2 updates, release build only.

The release bundle carries Contents/Frameworks/Sparkle.framework and the
feed and public key in Info.plist (packaging/build-release-app.sh). The dev
build has no framework, so `start()` returns None and the app shows no
"Check for Updates…" item.

Automatic checks are off in Info.plist; the first-run setup window turns
them on (SUEnableAutomaticChecks / SUAutomaticallyUpdate in the app's
defaults) when the user opts in.
"""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)


def start():
    """Start Sparkle's standard updater; return its controller, or None."""
    import AppKit
    import objc

    frameworks = AppKit.NSBundle.mainBundle().privateFrameworksPath()
    framework = Path(frameworks or "") / "Sparkle.framework"
    if not frameworks or not framework.is_dir():
        return None
    try:
        objc.loadBundle("Sparkle", bundle_path=str(framework), module_globals={})
        controller_class = objc.lookUpClass("SPUStandardUpdaterController")
        controller = controller_class.alloc().initWithStartingUpdater_updaterDelegate_userDriverDelegate_(
            True, None, None
        )
    except Exception:
        log.exception("couldn't start Sparkle")
        return None
    log.info("Sparkle updater started")
    return controller


def check_for_updates(controller) -> None:
    """Open Sparkle's update window. The app is a menu-bar accessory, so
    bring it forward first or the window opens behind other apps."""
    import AppKit

    AppKit.NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
    controller.checkForUpdates_(None)
