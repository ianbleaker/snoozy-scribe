"""The Chat window (#179): a plain chat with the model server's chat models,
for trying the host's models (like LM Studio's chat tab). Conversation
features belong in client apps (design/model-server.md, "What moved out").

It talks to the gateway like any other client (chat_client.py): the URL and
key from server.json, `X-Scribe-Client: Scribe Chat`, no sampling fields. The
history lives in memory for the window's lifetime; nothing is written to
disk. A reply streams on a worker thread, and every event reaches the views
through `callAfter`, in order. Main thread only otherwise.

Opened from the menu's "Chat…". Built once and kept; closing it stops a
reply that's streaming.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import AppKit
import Foundation
from PyObjCTools.AppHelper import callAfter

from snoozy_scribe import chat_client, cocoa_ui, identity, model_library
from snoozy_scribe.settings_sections.model_picker import set_warning, warning_line

WINDOW_SIZE = (640, 720)
MIN_SIZE = (480, 420)
MARGIN = cocoa_ui.SECTION_SPACING
TURN_SPACING = 16
BUBBLE_PADDING = 12
BUBBLE_RADIUS = 12
SYSTEM_PROMPT_HEIGHT = 64
SERVER_OFF = "The model server is off. Turn it on in Settings › Sharing."
UNREACHABLE = "Couldn't reach the model server."
MODEL_TOOLTIP = "Another model loads beside the chat role's, if memory allows."
# Within this many points of the bottom counts as "following" the reply.
FOLLOW_SLACK = 40


def _wrapping_label(text: str, size: float = 13, secondary: bool = False):
    label = AppKit.NSTextField.wrappingLabelWithString_(text)
    label.setFont_(AppKit.NSFont.systemFontOfSize_(size))
    label.setSelectable_(True)
    if secondary:
        label.setTextColor_(AppKit.NSColor.secondaryLabelColor())
    label.setContentCompressionResistancePriority_forOrientation_(
        AppKit.NSLayoutPriorityDefaultLow, AppKit.NSLayoutConstraintOrientationHorizontal
    )
    return label


def _markdown(text: str, font) -> AppKit.NSAttributedString | None:
    """`text` with inline Markdown (bold, italic, code, links) rendered in
    `font`, or None when it doesn't parse."""
    try:
        options = Foundation.NSAttributedStringMarkdownParsingOptions.alloc().init()
        inline = Foundation.NSAttributedStringMarkdownInterpretedSyntaxInlineOnlyPreservingWhitespace
        options.setInterpretedSyntax_(inline)
        parsed, _error = Foundation.NSAttributedString.alloc().initWithMarkdownString_options_baseURL_error_(
            text, options, None, None
        )
    except Exception:
        return None
    if parsed is None:
        return None
    result = parsed.mutableCopy()
    whole = Foundation.NSMakeRange(0, result.length())
    result.addAttribute_value_range_(AppKit.NSFontAttributeName, font, whole)
    result.addAttribute_value_range_(AppKit.NSForegroundColorAttributeName, AppKit.NSColor.labelColor(), whole)
    manager = AppKit.NSFontManager.sharedFontManager()
    size = font.pointSize()

    def styled(intent, intent_range, _stop):
        if not intent:
            return
        intent = int(intent)
        styled_font = font
        if intent & 4:  # code
            styled_font = AppKit.NSFont.monospacedSystemFontOfSize_weight_(size, AppKit.NSFontWeightRegular)
        if intent & 2:  # strongly emphasized
            styled_font = manager.convertFont_toHaveTrait_(styled_font, AppKit.NSBoldFontMask)
        if intent & 1:  # emphasized
            styled_font = manager.convertFont_toHaveTrait_(styled_font, AppKit.NSItalicFontMask)
        result.addAttribute_value_range_(AppKit.NSFontAttributeName, styled_font, intent_range)
        if intent & 32:  # strikethrough
            result.addAttribute_value_range_(
                AppKit.NSStrikethroughStyleAttributeName, AppKit.NSUnderlineStyleSingle, intent_range
            )

    result.enumerateAttribute_inRange_options_usingBlock_(
        Foundation.NSInlinePresentationIntentAttributeName, whole, 0, styled
    )
    return result


class _AssistantTurn:
    """One reply's views: Thinking (hidden until reasoning arrives), the
    answer, the stats line and an error line."""

    def __init__(self, targets: list) -> None:
        self.reasoning = ""
        self.content = ""
        self.usage: dict | None = None
        self.timings: dict | None = None
        self.ttft_s: float | None = None
        self.thinking_text = _wrapping_label("", size=12, secondary=True)
        self.thinking = cocoa_ui.disclosure("Thinking", self.thinking_text, targets)
        self.thinking.setHidden_(True)
        self.answer = _wrapping_label("")
        self.stats = _wrapping_label("", size=11, secondary=True)
        self.stats.setHidden_(True)
        # The shared inline warning line (orange, with the triangle), wrapping.
        self.error, self.error_text = warning_line()
        self.error_text.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        self.error_text.setMaximumNumberOfLines_(0)
        self.error_text.setContentCompressionResistancePriority_forOrientation_(
            AppKit.NSLayoutPriorityDefaultLow, AppKit.NSLayoutConstraintOrientationHorizontal
        )
        self.view = cocoa_ui.stack([self.thinking, self.answer, self.stats, self.error], spacing=6, fill=True)

    def labels(self) -> list:
        return [self.thinking_text, self.answer, self.stats, self.error_text]

    def show_error(self, message: str) -> None:
        set_warning(self.error, self.error_text, message)


class ChatWindow:
    """The Chat window. `on_open_settings()` opens Settings › Sharing."""

    def __init__(self, on_open_settings: Callable[[], None]) -> None:
        self._on_open_settings = on_open_settings
        self._targets: list = []
        self._window = None
        # Sent turns ({"role", "content"}) the next request carries.
        self._history: list[dict] = []
        self._labels: list = []
        # The reply streaming now: its serial, turn, the user turn it answers
        # and the open httpx response (for Stop).
        self._serial = 0
        self._turn: _AssistantTurn | None = None
        self._pending_user: dict | None = None
        self._response = None
        self._stopping = False

    # --- window ----------------------------------------------------------------

    def show(self) -> None:
        AppKit.NSApplication.sharedApplication()
        if self._window is None:
            self._build()
        elif self._window.isMiniaturized():
            self._window.deminiaturize_(None)
        self._refresh_models()
        self._check_server()
        cocoa_ui.ensure_main_menu(identity.APP_NAME)
        cocoa_ui.window_opened(self)
        AppKit.NSApp.activateIgnoringOtherApps_(True)
        self._window.makeKeyAndOrderFront_(None)
        self._window.makeFirstResponder_(self._input)

    def _closed(self) -> None:
        self._stop()
        cocoa_ui.window_closed(self)

    def _build(self) -> None:
        t = self._targets
        style = (
            AppKit.NSWindowStyleMaskTitled
            | AppKit.NSWindowStyleMaskClosable
            | AppKit.NSWindowStyleMaskMiniaturizable
            | AppKit.NSWindowStyleMaskResizable
        )
        window = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            AppKit.NSMakeRect(0, 0, *WINDOW_SIZE), style, AppKit.NSBackingStoreBuffered, False
        )
        window.setTitle_("Chat")
        window.setReleasedWhenClosed_(False)
        window.setContentMinSize_(MIN_SIZE)
        self._delegate = cocoa_ui.Delegate(will_close=self._closed, became_key=self._check_server)
        window.setDelegate_(self._delegate)
        self._window = window

        # Toolbar: model, reasoning, New chat.
        self._model = cocoa_ui.popup([], None, t, 280)
        self._model.setToolTip_(MODEL_TOOLTIP)
        self._effort = cocoa_ui.popup([(title, value) for title, value in chat_client.EFFORTS], None, t, 90)
        self._effort.selectItemAtIndex_(self._effort.indexOfItemWithRepresentedObject_(chat_client.DEFAULT_EFFORT))
        spacer = AppKit.NSView.alloc().init()
        spacer.setContentHuggingPriority_forOrientation_(1, AppKit.NSLayoutConstraintOrientationHorizontal)
        toolbar = cocoa_ui.stack(
            [
                cocoa_ui.label("Model"),
                self._model,
                cocoa_ui.label("Reasoning"),
                self._effort,
                spacer,
                cocoa_ui.button("New chat", lambda _s: self._new_chat(), t),
            ],
            vertical=False,
            spacing=8,
        )

        # System prompt, collapsed.
        self._system = AppKit.NSTextView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, 400, SYSTEM_PROMPT_HEIGHT))
        self._system.setRichText_(False)
        self._system.setFont_(AppKit.NSFont.systemFontOfSize_(13))
        self._system.setAutomaticQuoteSubstitutionEnabled_(False)
        self._system.setVerticallyResizable_(True)
        self._system.setAutoresizingMask_(AppKit.NSViewWidthSizable)
        self._system.textContainer().setWidthTracksTextView_(True)
        system_scroll = cocoa_ui.scroll_view(self._system, SYSTEM_PROMPT_HEIGHT)
        system = cocoa_ui.disclosure("System prompt", system_scroll, t)

        # Server off: a message and a way to Settings.
        off_label = _wrapping_label(SERVER_OFF, size=12, secondary=True)
        self._labels.append(off_label)
        self._off_row = cocoa_ui.stack(
            [off_label, cocoa_ui.button("Open Settings", lambda _s: self._on_open_settings(), t)],
            vertical=False,
            spacing=8,
        )

        # Transcript: a scrolling, top-down stack of turns.
        self._turns = cocoa_ui.stack([], spacing=TURN_SPACING, fill=True)
        self._turns.setTranslatesAutoresizingMaskIntoConstraints_(False)
        document = cocoa_ui.FlippedView.alloc().init()
        document.setTranslatesAutoresizingMaskIntoConstraints_(False)
        document.addSubview_(self._turns)
        self._scroll = AppKit.NSScrollView.alloc().init()
        self._scroll.setHasVerticalScroller_(True)
        self._scroll.setDrawsBackground_(False)
        self._scroll.setTranslatesAutoresizingMaskIntoConstraints_(False)
        self._scroll.setDocumentView_(document)
        self._scroll.setContentHuggingPriority_forOrientation_(1, AppKit.NSLayoutConstraintOrientationVertical)
        clip = self._scroll.contentView()
        for a, b in (
            (self._turns.leadingAnchor(), document.leadingAnchor()),
            (self._turns.trailingAnchor(), document.trailingAnchor()),
            (self._turns.topAnchor(), document.topAnchor()),
            (self._turns.bottomAnchor(), document.bottomAnchor()),
            (document.leadingAnchor(), clip.leadingAnchor()),
            (document.trailingAnchor(), clip.trailingAnchor()),
            (document.topAnchor(), clip.topAnchor()),
        ):
            a.constraintEqualToAnchor_(b).setActive_(True)
        # Wrapping labels need their width: re-measure when the window resizes.
        clip.setPostsFrameChangedNotifications_(True)
        self._resize_observer = cocoa_ui.ActionTarget(lambda _n: self._fit_labels())
        Foundation.NSNotificationCenter.defaultCenter().addObserver_selector_name_object_(
            self._resize_observer, "perform:", AppKit.NSViewFrameDidChangeNotification, clip
        )

        # Input and Send/Stop.
        self._input = cocoa_ui.text_field("Message")
        self._input.setContentHuggingPriority_forOrientation_(1, AppKit.NSLayoutConstraintOrientationHorizontal)
        # Return reaches Send through its key equivalent alone: an action on the
        # field as well would fire a second time and stop the reply just sent.
        self._send = cocoa_ui.button("Send", lambda _s: self._send_or_stop(), t)
        self._send.setKeyEquivalent_("\r")
        input_row = cocoa_ui.stack([self._input, self._send], vertical=False, spacing=8)

        column = cocoa_ui.stack([toolbar, system, self._off_row, self._scroll, input_row], spacing=12, fill=True)
        column.setTranslatesAutoresizingMaskIntoConstraints_(False)
        root = AppKit.NSView.alloc().init()
        root.addSubview_(column)
        for a, b in (
            (column.leadingAnchor(), root.leadingAnchor()),
            (column.topAnchor(), root.topAnchor()),
            (root.trailingAnchor(), column.trailingAnchor()),
            (root.bottomAnchor(), column.bottomAnchor()),
        ):
            a.constraintEqualToAnchor_constant_(b, MARGIN).setActive_(True)
        window.setContentView_(root)
        window.center()

    # --- model list and server state -------------------------------------------

    def _refresh_models(self) -> None:
        from snoozy_scribe.server import models

        chosen = self._model.selectedItem().representedObject() if self._model.selectedItem() else None
        cached = [repo.repo_id for repo in models.cached_repos()]
        items = chat_client.model_choices(
            chat_client.default_model(),
            model_library.choices(model_library.TEXT, models.default_model("chat"), cached=cached),
            models.is_downloaded,
        )
        self._model.removeAllItems()
        for title, value in items:
            self._model.addItemWithTitle_(title)
            self._model.lastItem().setRepresentedObject_(value)
        index = self._model.indexOfItemWithRepresentedObject_(chosen) if chosen else -1
        self._model.selectItemAtIndex_(max(index, 0))

    def _check_server(self) -> bool:
        """Show or hide the server-off row; True when the server is on."""
        if self._window is None:
            return False
        on = chat_client.server_endpoint() is not None
        self._off_row.setHidden_(on)
        self._update_send()
        return on

    def _update_send(self) -> None:
        streaming = self._turn is not None
        self._send.setTitle_("Stop" if streaming else "Send")
        # Return sends; it never stops a reply (Stop is a click).
        self._send.setKeyEquivalent_("" if streaming else "\r")
        # Stop always works; Send needs the server on.
        self._send.setEnabled_(streaming or self._off_row.isHidden())

    # --- turns -----------------------------------------------------------------

    def _add_view(self, view, labels: list) -> None:
        self._turns.addArrangedSubview_(view)
        self._labels += labels
        self._fit_labels()

    def _user_bubble(self, text: str):
        label = _wrapping_label(text)
        box = AppKit.NSBox.alloc().init()
        box.setBoxType_(AppKit.NSBoxCustom)
        box.setTitlePosition_(AppKit.NSNoTitle)
        box.setBorderWidth_(0)
        box.setCornerRadius_(BUBBLE_RADIUS)
        box.setFillColor_(AppKit.NSColor.quaternarySystemFillColor())
        box.setContentViewMargins_((0, 0))
        # Pinned by constraints so the box grows with the wrapped text.
        content = box.contentView()
        content.addSubview_(label)
        cocoa_ui.pin_edges(label, content, BUBBLE_PADDING)
        return box, label

    def _fit_labels(self) -> None:
        """Give every wrapping label the transcript's width, so it wraps
        rather than widening the window."""
        width = self._scroll.contentView().bounds().size.width
        for label in self._labels:
            bubble = label.superview() is not None and isinstance(label.superview().superview(), AppKit.NSBox)
            inset = 2 * BUBBLE_PADDING if bubble else 0
            label.setPreferredMaxLayoutWidth_(max(width - inset - 8, 100))

    def _following(self) -> bool:
        clip = self._scroll.contentView()
        document = self._scroll.documentView()
        bottom = clip.bounds().origin.y + clip.bounds().size.height
        return document.frame().size.height - bottom <= FOLLOW_SLACK

    def _scroll_to_bottom(self) -> None:
        document = self._scroll.documentView()
        document.layoutSubtreeIfNeeded()
        clip = self._scroll.contentView()
        y = max(0.0, document.frame().size.height - clip.bounds().size.height)
        clip.scrollToPoint_((0, y))
        self._scroll.reflectScrolledClipView_(clip)

    def _new_chat(self) -> None:
        self._stop()
        self._history = []
        for view in list(self._turns.arrangedSubviews()):
            self._turns.removeArrangedSubview_(view)
            view.removeFromSuperview()
        self._labels = [label for label in self._labels if label.window() is not None]

    # --- sending ---------------------------------------------------------------

    def _send_or_stop(self) -> None:
        if self._turn is not None:
            self._stop()
            return
        text = self._input.stringValue().strip()
        if not text:
            return
        endpoint = chat_client.server_endpoint()
        if endpoint is None:
            self._check_server()
            return
        self._off_row.setHidden_(True)
        url, key = endpoint
        user = {"role": "user", "content": text}
        body = chat_client.build_request(
            [*self._history, user],
            self._system.string(),
            self._model.selectedItem().representedObject(),
            self._effort.selectedItem().representedObject(),
        )
        self._input.setStringValue_("")
        bubble, label = self._user_bubble(text)
        self._add_view(bubble, [label])
        turn = _AssistantTurn(self._targets)
        self._add_view(turn.view, turn.labels())
        self._scroll_to_bottom()
        self._serial += 1
        self._turn, self._pending_user, self._stopping = turn, user, False
        self._update_send()
        worker = threading.Thread(
            target=self._stream, args=(self._serial, url, key, body), name="chat-stream", daemon=True
        )
        worker.start()

    def _stop(self) -> None:
        if self._turn is None:
            return
        self._stopping = True
        response = self._response
        if response is not None:
            try:
                response.close()
            except Exception:
                pass

    def _stream(self, serial: int, url: str, key: str | None, body: dict) -> None:
        """Worker thread: send the request and hand each event to the main thread."""
        import httpx

        parser = chat_client.StreamParser()
        started = time.monotonic()
        ttft = None
        try:
            with httpx.Client(timeout=httpx.Timeout(None, connect=10.0)) as client:
                with client.stream(
                    "POST", f"{url}/v1/chat/completions", json=body, headers=chat_client.headers(key)
                ) as response:
                    self._response = response
                    if response.status_code >= 400:
                        message = chat_client.error_message(response.status_code, response.read())
                        callAfter(self._failed, serial, message)
                        return
                    for chunk in response.iter_bytes():
                        if self._stopping:
                            break
                        for event in parser.feed(chunk):
                            if ttft is None and event.kind in ("content", "reasoning"):
                                ttft = time.monotonic() - started
                            callAfter(self._event, serial, event, ttft)
                    for event in parser.finish():
                        callAfter(self._event, serial, event, ttft)
        except Exception:
            if not self._stopping:
                callAfter(self._failed, serial, UNREACHABLE)
                return
        finally:
            self._response = None
        callAfter(self._finished, serial, self._stopping)

    # --- events (main thread) --------------------------------------------------

    def _event(self, serial: int, event: chat_client.Event, ttft: float | None) -> None:
        turn = self._turn
        if serial != self._serial or turn is None:
            return
        follow = self._following()
        if event.kind == "reasoning":
            turn.reasoning += event.text
            turn.thinking_text.setStringValue_(turn.reasoning)
            turn.thinking.setHidden_(False)
        elif event.kind == "content":
            turn.content += event.text
            turn.answer.setStringValue_(turn.content)
        elif event.kind == "usage":
            turn.usage, turn.timings = event.usage, event.timings
        turn.ttft_s = ttft
        if follow:
            self._scroll_to_bottom()

    def _finished(self, serial: int, stopped: bool) -> None:
        turn = self._turn
        if serial != self._serial or turn is None:
            return
        text = turn.content.strip()
        if text:
            rendered = _markdown(text, turn.answer.font())
            if rendered is not None:
                turn.answer.setAttributedStringValue_(rendered)
            self._history += [self._pending_user, {"role": "assistant", "content": text}]
        line = chat_client.format_stats(turn.usage, turn.timings, turn.ttft_s)
        if stopped:
            line = f"{line} · (stopped)" if line else "(stopped)"
        turn.stats.setStringValue_(line)
        turn.stats.setHidden_(not line)
        if not text and not stopped:
            turn.answer.setStringValue_("(no reply)")
            turn.answer.setTextColor_(AppKit.NSColor.secondaryLabelColor())
        self._end_turn()

    def _failed(self, serial: int, message: str) -> None:
        turn = self._turn
        if serial != self._serial or turn is None:
            return
        # The user message stays on screen but isn't sent again.
        turn.show_error(message)
        self._end_turn()
        self._check_server()

    def _end_turn(self) -> None:
        self._turn = self._pending_user = None
        self._stopping = False
        self._update_send()
        if self._following():
            self._scroll_to_bottom()
