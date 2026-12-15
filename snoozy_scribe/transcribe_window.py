"""The Transcribe audio window: run transcribe.py on an audio input.

Runs transcribe.py as a subprocess (snoozy_scribe.transcribe_runner),
streaming its stdout into a log and its `@@PROGRESS@@` JSON events into a
progress bar. The window holds only the per-run inputs (audio, separate
files, output name, time window, shared mic, speaker name). The model, output
folder, timestamps, [inaudible], bleed markers and saving the log come from
Settings › Transcription, read when Start is pressed, so a change made during
a run applies to the next one. Exposes only a subset of the CLI's flags; see
docs/audio-file-transcription.md.

Opened from the menu's "Transcribe Audio…" and from the floating
"Transcribe audio…" button in Settings › Transcription. Built once and kept,
so closing it mid-run only hides it; quitting the app terminates the run.
Main thread only, except the runner's reader thread, which hands everything
over with `callAfter`.
"""
from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import AppKit
import Foundation
from PyObjCTools.AppHelper import callAfter

from snoozy_scribe import cocoa_ui, identity
from snoozy_scribe.audio_input import AUDIO_EXTENSIONS, InputError, InputKind, detect_input
from snoozy_scribe.config import ConfigError, transcription_settings
from snoozy_scribe.models import transcription_model
from snoozy_scribe.settings_sections.controls import ON, set_on
from snoozy_scribe.settings_sections.model_picker import set_warning, warning_line
from snoozy_scribe.settings_store import effective_config_or_empty
from snoozy_scribe.transcribe_runner import TranscribeRun, build_argv, traceback_from

# Status words are lowercase (design language, Status lines).
PHASE_LABELS = {"vad": "analyzing speech", "transcribe": "transcribing"}
INPUT_FILETYPES = ["zip", *(ext.lstrip(".") for ext in sorted(AUDIO_EXTENSIONS))]
FIELD_WIDTH = 260
TIME_WIDTH = 140
LOG_MIN_HEIGHT = 240


def _sized_field(placeholder: str, width: float):
    field = cocoa_ui.text_field(placeholder)
    field.setTranslatesAutoresizingMaskIntoConstraints_(False)
    field.widthAnchor().constraintEqualToConstant_(width).setActive_(True)
    return field


def _lower_first(text: str) -> str:
    return text[:1].lower() + text[1:]


def _shared_settings():
    try:
        return transcription_settings(effective_config_or_empty())
    except ConfigError:
        return transcription_settings({})


class TranscribeRunGroup:
    """The window's content: `view` is the form group followed by the
    buttons, progress, status and log. `on_layout()` runs when its height
    changes (the Detected row or the log shown or hidden); `on_open_settings()`
    opens Settings › Transcription."""

    def __init__(
        self,
        targets: list,
        on_layout: Callable[[], None] = lambda: None,
        on_open_settings: Callable[[], None] | None = None,
    ) -> None:
        self._targets = targets
        self._on_layout = on_layout
        self._on_open_settings = on_open_settings
        self._proc: TranscribeRun | None = None
        self._cancelling = False
        self._result: dict | None = None
        self._output_path: Path | None = None
        # Set when a --separate run finished with several transcripts.
        self._batch_output_dir: Path | None = None
        self._run_output_dir: Path | None = None
        # The input's detected kind, or None when blank or unusable.
        self._input_kind: InputKind | None = None
        self._run_start = 0.0
        # Windowed runs don't save partial output, so cancelling one loses it.
        self._windowed = False
        # Read at Start: whether to save the log once the run is done.
        self._save_log_on_done = False
        self._elapsed_timer = cocoa_ui.Repeater(1, self._tick_elapsed)
        # Quitting the app mustn't leave transcribe.py running. The
        # notification center holds its observer weakly, like the targets.
        self._terminate_observer = cocoa_ui.ActionTarget(lambda _n: self._terminate_child())
        Foundation.NSNotificationCenter.defaultCenter().addObserver_selector_name_object_(
            self._terminate_observer, "perform:", AppKit.NSApplicationWillTerminateNotification, None
        )
        self.view = self._build()
        self._set_idle()
        cocoa_ui.set_row_hidden(self._detected_row, True)

    # --- build ---------------------------------------------------------------

    def _build(self):
        t = self._targets
        self._input_delegate = cocoa_ui.Delegate(text_changed=lambda _n: self._refresh_detected())
        self.input_entry = cocoa_ui.text_field("Blank = oldest .zip in the drop folder", self._input_delegate)
        self.input_entry.setTranslatesAutoresizingMaskIntoConstraints_(False)
        self.input_entry.widthAnchor().constraintGreaterThanOrEqualToConstant_(160).setActive_(True)
        self.input_entry.setContentHuggingPriority_forOrientation_(1, AppKit.NSLayoutConstraintOrientationHorizontal)
        self.file_button = cocoa_ui.button("File…", lambda _s: self._pick_file(), t)
        self.folder_button = cocoa_ui.button("Folder…", lambda _s: self._pick_folder(), t)
        input_title = cocoa_ui.label("Audio input")
        input_title.setContentHuggingPriority_forOrientation_(
            AppKit.NSLayoutPriorityDefaultHigh, AppKit.NSLayoutConstraintOrientationHorizontal
        )
        input_row = cocoa_ui.stack(
            [input_title, self.input_entry, self.file_button, self.folder_button], vertical=False, spacing=8
        )

        self.detected_label = cocoa_ui.label("", secondary=True)
        # An unusable input is an inline warning, not a detection result.
        self._input_warning, self._input_warning_text = warning_line()
        # Input errors can be long; wrap them rather than widen the window.
        for text in (self.detected_label, self._input_warning_text):
            text.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
            text.setMaximumNumberOfLines_(0)
            text.setContentCompressionResistancePriority_forOrientation_(
                AppKit.NSLayoutPriorityDefaultLow, AppKit.NSLayoutConstraintOrientationHorizontal
            )
        self._detected_row = cocoa_ui.stack([self.detected_label, self._input_warning], spacing=0)

        self.separate_check = cocoa_ui.checkbox("Transcribe each file separately", lambda _s: self._apply_input_rules(), t)
        self.output_entry = _sized_field("Blank = slugified title", FIELD_WIDTH)
        self.start_entry = _sized_field("Start (HH:MM:SS)", TIME_WIDTH)
        self.end_entry = _sized_field("End (HH:MM:SS)", TIME_WIDTH)
        self.shared_mic_entry = _sized_field("e.g. bob42@01:44:00=Bob,Carol; separate several with ;", FIELD_WIDTH)
        self.speaker_entry = _sized_field("Blank = Speaker", FIELD_WIDTH)

        form = cocoa_ui.group(
            [
                input_row,
                self._detected_row,
                cocoa_ui.row(self.separate_check),
                cocoa_ui.row("Output name", self.output_entry),
                cocoa_ui.row("Time window", self.start_entry, cocoa_ui.label("to"), self.end_entry),
                cocoa_ui.row("Shared mic", self.shared_mic_entry),
                cocoa_ui.row("Speaker name", self.speaker_entry),
            ],
            heading="Transcribe",
            help="Model, output folder, timestamps and markers come from Settings › Transcription. "
            "A blank time window transcribes the whole recording.",
        )

        self.start_button = cocoa_ui.button("Start", lambda _s: self._start(), t)
        self.cancel_button = cocoa_ui.button("Cancel", lambda _s: self._cancel(), t)
        self.open_transcript_button = cocoa_ui.button("Open transcript", lambda _s: self._open_transcript(), t)
        self.open_folder_button = cocoa_ui.button("Open folder", lambda _s: self._open_folder(), t)
        leading = (
            cocoa_ui.button("Transcription Settings…", lambda _s: self._on_open_settings(), t)
            if self._on_open_settings is not None
            else ""
        )
        buttons = cocoa_ui.row(leading, self.start_button, self.open_transcript_button, self.open_folder_button)

        self.progress_bar = AppKit.NSProgressIndicator.alloc().init()
        self.progress_bar.setStyle_(AppKit.NSProgressIndicatorStyleBar)
        self.progress_bar.setIndeterminate_(False)
        self.progress_bar.setMinValue_(0)
        self.progress_bar.setMaxValue_(100)
        self.progress_bar.setDoubleValue_(0)
        self.progress_bar.setContentHuggingPriority_forOrientation_(1, AppKit.NSLayoutConstraintOrientationHorizontal)
        # Cancel sits beside the bar it stops (design language, Progress).
        progress_row = cocoa_ui.stack([self.progress_bar, self.cancel_button], vertical=False, spacing=8)
        self.status_label = cocoa_ui.label("idle", secondary=True)
        self.status_label.setFont_(AppKit.NSFont.monospacedDigitSystemFontOfSize_weight_(13, AppKit.NSFontWeightRegular))
        self.elapsed_label = cocoa_ui.label("", secondary=True)
        self.elapsed_label.setFont_(AppKit.NSFont.monospacedDigitSystemFontOfSize_weight_(13, AppKit.NSFontWeightRegular))
        status_row = cocoa_ui.row(self.status_label, self.elapsed_label)

        self.log = AppKit.NSTextView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, 400, LOG_MIN_HEIGHT))
        self.log.setEditable_(False)
        self.log.setSelectable_(True)
        self.log.setRichText_(False)
        self.log.setMinSize_((0, LOG_MIN_HEIGHT))
        self.log.setMaxSize_((1e7, 1e7))
        self.log.setVerticallyResizable_(True)
        self.log.setHorizontallyResizable_(False)
        self.log.setAutoresizingMask_(AppKit.NSViewWidthSizable)
        self.log.textContainer().setWidthTracksTextView_(True)
        self._log_font = AppKit.NSFont.fontWithName_size_("Menlo", 12) or AppKit.NSFont.userFixedPitchFontOfSize_(12)
        self.log.setFont_(self._log_font)
        self._log = cocoa_ui.disclosure(
            "Log", cocoa_ui.scroll_view(self.log, min_height=LOG_MIN_HEIGHT), t, on_toggle=lambda _e: self._on_layout()
        )

        return cocoa_ui.stack([form, buttons, progress_row, status_row, self._log], spacing=8, fill=True)

    # --- form state ----------------------------------------------------------

    def _set_form_enabled(self, enabled: bool) -> None:
        for widget in (
            self.input_entry,
            self.file_button,
            self.folder_button,
            self.output_entry,
            self.start_entry,
            self.end_entry,
            self.shared_mic_entry,
            self.separate_check,
            self.speaker_entry,
            self.start_button,
        ):
            widget.setEnabled_(enabled)
        if enabled:
            self._apply_input_rules()

    def _input_path(self) -> Path | None:
        text = self.input_entry.stringValue().strip()
        if not text:
            return None
        path = Path(text).expanduser()
        # Relative paths mean the home folder; _build_argv passes this
        # resolved path, so transcribe.py never depends on the cwd.
        return path if path.is_absolute() else Path.home() / path

    def _refresh_detected(self) -> None:
        path = self._input_path()
        self._input_kind = None
        text = error = ""
        if path is not None:
            try:
                detected = detect_input(path)
            except InputError as e:
                error = str(e)
            else:
                self._input_kind = detected.kind
                text = {
                    InputKind.CRAIG_ZIP: "Craig export",
                    InputKind.CRAIG_FOLDER: "Craig export",
                    InputKind.SINGLE_FILE: "Single audio file",
                    InputKind.LOOSE_FOLDER: f"Folder: {len(detected.audio_files)} audio files",
                }[detected.kind]
        self.detected_label.setStringValue_(f"Detected: {text}" if text else "")
        self.detected_label.setHidden_(not text)
        set_warning(self._input_warning, self._input_warning_text, error or None)
        # The row shows only once there's something to report.
        cocoa_ui.set_row_hidden(self._detected_row, not (text or error))
        self._on_layout()
        self._apply_input_rules()

    def _separate(self) -> bool:
        return self._input_kind is InputKind.LOOSE_FOLDER and self.separate_check.state() == ON

    def _apply_input_rules(self) -> None:
        """Enable only the fields that apply to the detected input."""
        if self._proc is not None:
            return
        if self._input_kind is not InputKind.LOOSE_FOLDER:
            set_on(self.separate_check, False)
        separate = self._separate()
        self.separate_check.setEnabled_(self._input_kind is InputKind.LOOSE_FOLDER)
        self.speaker_entry.setEnabled_(self._input_kind is InputKind.SINGLE_FILE or separate)
        for widget in (self.output_entry, self.start_entry, self.end_entry, self.shared_mic_entry):
            widget.setEnabled_(not separate)

    def _set_idle(self) -> None:
        self._set_form_enabled(True)
        self.cancel_button.setEnabled_(False)
        self.open_transcript_button.setEnabled_(False)
        self.open_folder_button.setEnabled_(False)

    def _set_running(self) -> None:
        self._set_form_enabled(False)
        self.cancel_button.setEnabled_(True)
        self.open_transcript_button.setEnabled_(False)
        self.open_folder_button.setEnabled_(False)
        self.progress_bar.setDoubleValue_(0)
        self.status_label.setStringValue_("starting…")

    def _set_done(self, status: str = "done") -> None:
        self._set_form_enabled(True)
        self.cancel_button.setEnabled_(False)
        # A batch has no single transcript to open.
        self.open_transcript_button.setEnabled_(self._batch_output_dir is None)
        self.open_folder_button.setEnabled_(True)
        self.progress_bar.setDoubleValue_(100)
        self.status_label.setStringValue_(status)

    # --- pickers -------------------------------------------------------------

    def _pick_file(self) -> None:
        path = cocoa_ui.choose_path(False, str(_shared_settings().input_dir), INPUT_FILETYPES)
        if path:
            self._set_input(path)

    def _pick_folder(self) -> None:
        path = cocoa_ui.choose_path(True, str(_shared_settings().input_dir))
        if path:
            self._set_input(path)

    def _set_input(self, path: str) -> None:
        self.input_entry.setStringValue_(path)
        self._refresh_detected()

    # --- run -----------------------------------------------------------------

    def _build_argv(self, shared, model: str) -> list[str]:
        separate = self._separate()
        speaker = self.speaker_entry.stringValue().strip()
        # --separate rejects output name, window and shared mic; their entries
        # are disabled meanwhile. Validation (format, start < end, within the
        # recording) is left to transcribe.py, whose errors come back as an
        # `error` event.
        return build_argv(
            self._input_path(),
            output_dir=str(shared.output_dir),
            separate=separate,
            speaker=speaker if speaker and (separate or self._input_kind is InputKind.SINGLE_FILE) else None,
            output_name=None if separate else self.output_entry.stringValue().strip() or None,
            start=None if separate else self.start_entry.stringValue().strip() or None,
            end=None if separate else self.end_entry.stringValue().strip() or None,
            shared_mic=None if separate else self.shared_mic_entry.stringValue(),
            model=model,
            timestamps=shared.timestamp_mode,
            inaudible="show" if shared.show_inaudible_placeholders else "hide",
            bleed_markers="show" if shared.show_bleed_markers else "hide",
        )

    def _start(self) -> None:
        if self._proc is not None:
            return
        self._log_clear()
        self._cancelling = False
        self._result = None
        self._output_path = None
        self._batch_output_dir = None
        # The section's persistent choices, as they stand now.
        config = effective_config_or_empty()
        shared = _shared_settings()
        self._save_log_on_done = shared.save_gui_log
        self._run_output_dir = shared.output_dir
        self._windowed = not self._separate() and bool(
            self.start_entry.stringValue().strip() or self.end_entry.stringValue().strip()
        )
        argv = self._build_argv(shared, transcription_model(config))
        self._set_running()
        # The runner reports from its reader thread; everything reaches the UI
        # via callAfter, in order, so the exit always lands after the last line.
        self._proc = TranscribeRun(
            argv,
            on_line=lambda line: callAfter(self._log_append, line),
            on_event=lambda event: callAfter(self._on_event, event),
            on_exit=lambda code, tail: callAfter(self._on_exit, code, tail),
        )
        self._proc.start()
        self._run_start = time.monotonic()
        self._tick_elapsed()
        self._elapsed_timer.start()

    def _on_event(self, event: dict) -> None:
        phase = event.get("phase")
        if phase in PHASE_LABELS:
            pct = event["pct"]
            self.progress_bar.setDoubleValue_(pct)
            track = f" ({event['track']})" if event.get("track") else ""
            self.status_label.setStringValue_(f"{PHASE_LABELS[phase]} — {pct:.0f}%{track}")
        elif phase == "step":
            self.status_label.setStringValue_(f"{_lower_first(event['label'])}…")
        elif phase == "done":
            self._result = event
            self._output_path = Path(event["output_path"]) if event.get("output_path") else None
            if len(event.get("output_paths", [])) > 1:
                self._batch_output_dir = self._run_output_dir or self._output_path.parent
        elif phase == "error":
            self._result = event
            # A user cancel also ends in an error event; that one isn't a failure.
            if not self._cancelling:
                self._log_append(event["message"], "error")

    def _on_exit(self, returncode: int, stderr_tail: list[str]) -> None:
        self._proc = None
        if self._cancelling:
            self._log_append("Cancelled")
            self.status_label.setStringValue_("cancelled")
            self._set_idle()
        elif self._result is not None and self._result["phase"] == "done":
            failed = self._result.get("failed", [])
            for failure in failed:
                self._log_append(f"{failure['file']} failed: {failure['message']}", "error")
            if self._save_log_on_done:
                self._save_log()
            total = len(self._result.get("output_paths", [])) + len(failed)
            self._set_done(f"done — {len(failed)} of {total} failed" if failed else "done")
        else:
            if self._result is None:
                self._log_append(f"transcribe.py exited with code {returncode}", "error")
            self._log_traceback(stderr_tail)
            self.status_label.setStringValue_("failed")
            self._set_idle()

    def _log_traceback(self, stderr_tail: list[str]) -> None:
        traceback = traceback_from(stderr_tail)
        if traceback is not None:
            self._log_append(traceback, "error")

    def _tick_elapsed(self) -> None:
        elapsed = timedelta(seconds=round(time.monotonic() - self._run_start))
        self.elapsed_label.setStringValue_(f"Elapsed {elapsed}")
        if self._proc is None:
            self._elapsed_timer.stop()

    # --- cancel / quit -------------------------------------------------------

    def _cancel(self) -> None:
        if self._proc is None:
            return
        detail = "Windowed runs don't save progress." if self._windowed else "Progress so far is saved."
        if not cocoa_ui.ask_yes_no(
            "Stop transcription?", detail, yes_title="Stop", no_title="Keep going", destructive=True
        ):
            return
        # The run may have ended while the alert was up.
        if self._proc is not None:
            self._cancelling = True
            self.cancel_button.setEnabled_(False)
            self.status_label.setStringValue_("cancelling…")
            # The reader thread waits for the exit and reports it via
            # callAfter, so the UI never blocks on the child shutting down.
            self._proc.terminate()

    def _terminate_child(self) -> None:
        if self._proc is not None:
            self._proc.terminate()

    # --- done actions --------------------------------------------------------

    def _open_transcript(self) -> None:
        if self._output_path is not None:
            subprocess.run(["open", str(self._output_path)])

    def _open_folder(self) -> None:
        if self._batch_output_dir is not None:
            subprocess.run(["open", str(self._batch_output_dir)])
        elif self._output_path is not None:
            subprocess.run(["open", "-R", str(self._output_path)])

    # --- log -----------------------------------------------------------------

    def _log_append(self, text: str, tag: str | None = None) -> None:
        if tag == "error":
            # Failures are only explained in the log, so don't leave it hidden.
            if self._log._content.isHidden():
                cocoa_ui.set_expanded(self._log, True)
                self._on_layout()
        color = AppKit.NSColor.systemRedColor() if tag == "error" else AppKit.NSColor.textColor()
        attributed = AppKit.NSAttributedString.alloc().initWithString_attributes_(
            text + "\n",
            {AppKit.NSFontAttributeName: self._log_font, AppKit.NSForegroundColorAttributeName: color},
        )
        storage = self.log.textStorage()
        storage.appendAttributedString_(attributed)
        self.log.scrollRangeToVisible_((storage.length(), 0))

    def _save_log(self) -> None:
        # Kept next to the transcript (and its .errors.md), as `<name>.log`;
        # a batch's goes in its output folder as `batch-<timestamp>.log`.
        if self._batch_output_dir is not None:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            log_path = self._batch_output_dir / f"batch-{stamp}.log"
        else:
            assert self._output_path is not None
            log_path = self._output_path.with_suffix(".log")
        try:
            log_path.write_text(self.log.string() + "\n")
        except OSError as e:
            self._log_append(f"Couldn't save the log to {log_path}: {e}", "error")

    def _log_clear(self) -> None:
        self.log.setString_("")

WINDOW_WIDTH = 600


class TranscribeWindow:
    """The window around a TranscribeRunGroup. Its height follows the content
    (the log opening grows it); it isn't resizable. `on_open_settings()`
    opens Settings › Transcription."""

    def __init__(self, on_open_settings: Callable[[], None]) -> None:
        self._targets: list = []
        self._window = None
        self._on_open_settings = on_open_settings
        self._group: TranscribeRunGroup | None = None

    def show(self) -> None:
        AppKit.NSApplication.sharedApplication()
        if self._window is None:
            self._build()
        elif self._window.isMiniaturized():
            self._window.deminiaturize_(None)
        cocoa_ui.ensure_main_menu(identity.APP_NAME)
        cocoa_ui.window_opened(self)
        AppKit.NSApp.activateIgnoringOtherApps_(True)
        self._window.makeKeyAndOrderFront_(None)

    def _build(self) -> None:
        glass = cocoa_ui.has_glass()
        style = (
            AppKit.NSWindowStyleMaskTitled | AppKit.NSWindowStyleMaskClosable | AppKit.NSWindowStyleMaskMiniaturizable
        )
        if glass:
            style |= AppKit.NSWindowStyleMaskFullSizeContentView
        window = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            AppKit.NSMakeRect(0, 0, WINDOW_WIDTH, 400), style, AppKit.NSBackingStoreBuffered, False
        )
        window.setTitle_("Transcribe audio")
        window.setReleasedWhenClosed_(False)
        self._delegate = cocoa_ui.Delegate(will_close=lambda: cocoa_ui.window_closed(self))
        window.setDelegate_(self._delegate)
        self._window = window
        self._group = TranscribeRunGroup(self._targets, on_layout=self._fit, on_open_settings=self._on_open_settings)
        view = self._group.view
        view.setTranslatesAutoresizingMaskIntoConstraints_(False)
        if glass:
            # The Settings glass shell without the sidebar (visual-language,
            # Transcribe audio window): the title sits on the glass above the
            # content panel.
            window.setTitlebarAppearsTransparent_(True)
            titlebar = window.frame().size.height - window.contentLayoutRect().size.height
            root = cocoa_ui.glass_shell(window, (WINDOW_WIDTH, 400))
            panel = cocoa_ui.shell_panel()
            panel.setTranslatesAutoresizingMaskIntoConstraints_(False)
            root.addSubview_(panel)
            inset = cocoa_ui.SHELL_INSET
            for a, b, k in (
                (panel.leadingAnchor(), root.leadingAnchor(), inset),
                (panel.topAnchor(), root.topAnchor(), titlebar),
                (root.trailingAnchor(), panel.trailingAnchor(), inset),
                (root.bottomAnchor(), panel.bottomAnchor(), inset),
            ):
                a.constraintEqualToAnchor_constant_(b, k).setActive_(True)
            container = panel.contentView()
        else:
            root = AppKit.NSView.alloc().init()
            window.setContentView_(root)
            container = root
        container.addSubview_(view)
        cocoa_ui.pin_edges(view, container, cocoa_ui.SECTION_SPACING)
        self._root = root
        self._fit()
        window.center()

    def _fit(self) -> None:
        """Size the window to its content, keeping its top edge in place."""
        if self._window is None or not hasattr(self, "_root"):
            return
        self._root.layoutSubtreeIfNeeded()
        height = self._root.fittingSize().height
        frame = self._window.frame()
        top = frame.origin.y + frame.size.height
        if self._window.styleMask() & AppKit.NSWindowStyleMaskFullSizeContentView:
            new = AppKit.NSMakeRect(0, 0, WINDOW_WIDTH, height)  # the content covers the titlebar
        else:
            new = self._window.frameRectForContentRect_(AppKit.NSMakeRect(0, 0, WINDOW_WIDTH, height))
        self._window.setFrame_display_(
            AppKit.NSMakeRect(frame.origin.x, top - new.size.height, new.size.width, new.size.height), True
        )
