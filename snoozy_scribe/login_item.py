"""Launch at login, through SMAppService."""

from __future__ import annotations

import logging

from snoozy_scribe import identity

log = logging.getLogger(__name__)


def _login_service():
    """SMAppService for this app, or None when not running as the app bundle.

    mainAppService() acts on the process's main bundle, which is Python itself
    when dictate.py runs from a terminal; registering that would open Python at
    login.
    """
    import AppKit
    import ServiceManagement

    if AppKit.NSBundle.mainBundle().bundleIdentifier() != identity.BUNDLE_ID:
        return None
    return ServiceManagement.SMAppService.mainAppService()


def login_item_enabled() -> bool:
    import ServiceManagement

    service = _login_service()
    return service is not None and service.status() == ServiceManagement.SMAppServiceStatusEnabled


def set_login_item(enabled: bool) -> str | None:
    """Register or unregister the app as a login item. Returns an error message, or None."""
    import ServiceManagement

    service = _login_service()
    if service is None:
        return f"Launch at login works only from {identity.APP_NAME}.app, not from a terminal."
    if enabled:
        ok, err = service.registerAndReturnError_(None)
    else:
        ok, err = service.unregisterAndReturnError_(None)
    if not ok:
        log.error(
            "couldn't %s login item: %s %s %s",
            "register" if enabled else "unregister",
            err.domain(),
            err.code(),
            err.localizedDescription(),
        )
        return str(err.localizedDescription())
    if enabled and service.status() == ServiceManagement.SMAppServiceStatusRequiresApproval:
        ServiceManagement.SMAppService.openSystemSettingsLoginItems()
        return f"Turn {identity.APP_NAME} on under Open at Login in System Settings."
    return None
