"""First-run setup window for the release build (#60).

`bootstrap.py` shows it when the libraries for the current lock or a
required model are missing. It only draws: the work (installing the
libraries, downloading the models) is a callable the bootstrap passes in,
run on a background thread that reports through a `Progress` the window
polls. A failure is a `SetupFailed` carrying the message to show, with
Retry and Quit.

Imports are the stdlib, PyObjC and `cocoa_ui`: nothing else is installed
when this runs.
"""

from __future__ import annotations

import os
import subprocess
import threading
from collections.abc import Callable

import AppKit
import Foundation

from snoozy_scribe import cocoa_ui

TITLE = "Setting up snoozy-scribe"
AUTO_UPDATE_TITLE = "Keep snoozy-scribe up to date automatically"
WIDTH = 460
MARGIN = 20
POLL_SECONDS = 0.2


class SetupFailed(Exception):
    """Raised by the setup work; its message is shown to the user as is."""


class Progress:
    """Status the worker thread writes and the window polls.

    `fraction` is 0-1, or None for an indeterminate bar.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._status = ""
        self._fraction: float | None = None

    def update(self, status: str, fraction: float | None = None) -> None:
        with self._lock:
            self._status = status
            self._fraction = fraction

    def snapshot(self) -> tuple[str, float | None]:
        with self._lock:
            return self._status, self._fraction


def relaunch() -> None:
    """Start a fresh copy of this app and quit this one.

    `open` passes no environment to the new process, so a SNOOZY_SCRIBE_HOME
    override is forwarded with `--env`. The short sleep lets this process
    exit first.
    """
    bundle_path = AppKit.NSBundle.mainBundle().bundlePath()
    command = ["open", "-n"]
    if os.environ.get("SNOOZY_SCRIBE_HOME"):
        command += ["--env", f"SNOOZY_SCRIBE_HOME={os.environ['SNOOZY_SCRIBE_HOME']}"]
    command.append(bundle_path)
    subprocess.Popen(["/bin/sh", "-c", 'sleep 1; exec "$@"', "sh", *command], start_new_session=True)
    AppKit.NSApp.terminate_(None)


def _wrapping_label(width: float):
    field = AppKit.NSTextField.wrappingLabelWithString_("")
    field.setPreferredMaxLayoutWidth_(width)
    field.setSelectable_(True)
    return field


class SetupWindow:
    """Title, status line, progress bar, the auto-update checkbox (when
    `ask_auto_update`), and an error message with Retry / Quit on failure.

    `work(progress)` runs on a background thread and raises SetupFailed (or
    anything else) on failure. On success `on_success(auto_update)` runs on
    the main thread, with the checkbox value or None when it wasn't shown.
    Closing the window quits the app.
    """

    def __init__(
        self,
        work: Callable[[Progress], None],
        ask_auto_update: bool,
        on_success: Callable[[bool | None], None],
        on_quit: Callable[[], None],
    ) -> None:
        self._work = work
        self._on_success = on_success
        self._on_quit = on_quit
        self._progress = Progress()
        self._outcome: tuple[str, str] | None = None  # ("ok" | "failed", message)
        self._outcome_lock = threading.Lock()
        self._targets: list = []
        self._timer = cocoa_ui.Repeater(POLL_SECONDS, self._poll)
        self._delegate = cocoa_ui.Delegate(will_close=self._closed)
        inner = WIDTH - 2 * MARGIN

        title = cocoa_ui.label(TITLE, size=15, bold=True)
        self._status = cocoa_ui.label("")
        self._bar = AppKit.NSProgressIndicator.alloc().init()
        self._bar.setStyle_(AppKit.NSProgressIndicatorStyleBar)
        self._bar.setMinValue_(0)
        self._bar.setMaxValue_(1)
        self._bar.widthAnchor().constraintEqualToConstant_(inner).setActive_(True)
        self._error = _wrapping_label(inner)
        self._error.setTextColor_(AppKit.NSColor.systemRedColor())
        self._error.setHidden_(True)
        self._checkbox = cocoa_ui.checkbox(AUTO_UPDATE_TITLE, lambda _s: None, self._targets)
        self._checkbox.setState_(AppKit.NSControlStateValueOn)
        self._checkbox.setHidden_(not ask_auto_update)
        self._ask_auto_update = ask_auto_update

        self._quit = cocoa_ui.button("Quit", lambda _s: self._quit_clicked(), self._targets)
        self._retry = cocoa_ui.button("Retry", lambda _s: self._start(), self._targets)
        self._retry.setKeyEquivalent_("\r")
        buttons = AppKit.NSStackView.stackViewWithViews_([self._quit, self._retry])
        buttons.setSpacing_(8)
        buttons.setHidden_(True)
        self._buttons = buttons
        button_row = AppKit.NSStackView.alloc().init()
        button_row.addView_inGravity_(buttons, AppKit.NSStackViewGravityTrailing)
        button_row.widthAnchor().constraintEqualToConstant_(inner).setActive_(True)
        self._button_row = button_row

        root = AppKit.NSStackView.stackViewWithViews_(
            [title, self._status, self._bar, self._error, self._checkbox, button_row]
        )
        root.setOrientation_(AppKit.NSUserInterfaceLayoutOrientationVertical)
        root.setAlignment_(AppKit.NSLayoutAttributeLeading)
        root.setSpacing_(12)
        root.setEdgeInsets_(Foundation.NSEdgeInsets(MARGIN, MARGIN, MARGIN, MARGIN))
        root.setCustomSpacing_afterView_(16, title)

        style = AppKit.NSWindowStyleMaskTitled | AppKit.NSWindowStyleMaskClosable
        window = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            AppKit.NSMakeRect(0, 0, WIDTH, 180), style, AppKit.NSBackingStoreBuffered, False
        )
        window.setTitle_(TITLE)
        window.setReleasedWhenClosed_(False)
        window.setDelegate_(self._delegate)
        window.setContentView_(root)
        self._window = window

    def show(self) -> None:
        self._fit()
        self._window.center()
        AppKit.NSApp.activateIgnoringOtherApps_(True)
        self._window.makeKeyAndOrderFront_(None)
        self._start()

    def _fit(self) -> None:
        """Resize the window to its content, keeping its top edge in place."""
        content = self._window.contentView()
        content.layoutSubtreeIfNeeded()
        size = content.fittingSize()
        frame = self._window.frame()
        new_frame = self._window.frameRectForContentRect_(AppKit.NSMakeRect(0, 0, WIDTH, size.height))
        top = frame.origin.y + frame.size.height
        new_frame.origin.x = frame.origin.x
        new_frame.origin.y = top - new_frame.size.height
        self._window.setFrame_display_(new_frame, True)

    # --- worker ------------------------------------------------------------------------

    def _start(self) -> None:
        with self._outcome_lock:
            self._outcome = None
        self._error.setHidden_(True)
        self._buttons.setHidden_(True)
        self._bar.setHidden_(False)
        self._fit()
        self._progress.update("Starting…")
        threading.Thread(target=self._run_work, name="setup", daemon=True).start()
        self._timer.start()
        self._poll()

    def _run_work(self) -> None:
        try:
            self._work(self._progress)
        except SetupFailed as e:
            self._finish("failed", str(e))
        except Exception as e:  # anything unclassified: show it rather than hang
            self._finish("failed", f"{type(e).__name__}: {e}")
        else:
            self._finish("ok", "")

    def _finish(self, kind: str, message: str) -> None:
        with self._outcome_lock:
            self._outcome = (kind, message)

    # --- main thread ---------------------------------------------------------------------

    def _poll(self) -> None:
        status, fraction = self._progress.snapshot()
        self._status.setStringValue_(status)
        if fraction is None:
            self._bar.setIndeterminate_(True)
            self._bar.startAnimation_(None)
        else:
            self._bar.stopAnimation_(None)
            self._bar.setIndeterminate_(False)
            self._bar.setDoubleValue_(fraction)

        with self._outcome_lock:
            outcome = self._outcome
        if outcome is None:
            return
        self._timer.stop()
        kind, message = outcome
        if kind == "ok":
            # Quitting to relaunch closes the window; that isn't the user quitting.
            self._window.setDelegate_(None)
            auto_update = self._checkbox.state() == AppKit.NSControlStateValueOn if self._ask_auto_update else None
            self._on_success(auto_update)
            return
        self._bar.stopAnimation_(None)
        self._bar.setHidden_(True)
        self._status.setStringValue_("Setup didn't finish.")
        self._error.setStringValue_(message)
        self._error.setHidden_(False)
        self._buttons.setHidden_(False)
        self._fit()
        self._window.makeFirstResponder_(self._retry)

    def _quit_clicked(self) -> None:
        self._window.close()

    def _closed(self) -> None:
        self._timer.stop()
        self._on_quit()
