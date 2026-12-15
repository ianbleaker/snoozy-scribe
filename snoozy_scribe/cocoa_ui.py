"""Small AppKit helpers shared by the app's windows.

Imports are limited to the stdlib and PyObjC (AppKit, Foundation, objc,
PyObjCTools): no rumps, yaml or `snoozy_scribe` modules. The packaged app's
setup window (#60) loads this before the full dependency set is installed.

AppKit holds targets, delegates and notification observers weakly. Every
owner keeps the objects created here in a Python list (`self._targets`), or
clicks and delegate calls silently do nothing.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable

import AppKit
import Foundation
import objc


class ActionTarget(AppKit.NSObject):
    """Wraps one Python callable; its action `perform:` calls `fn(sender)`."""

    def __new__(cls, fn: Callable):
        target = cls.alloc().init()
        target._fn = fn
        return target

    def perform_(self, sender):
        self._fn(sender)


class FlippedView(AppKit.NSView):
    """A scroll view's document view that lays out from the top. One shared
    class: Objective-C class names are process-wide, so a second definition
    under the same name fails to import."""

    def isFlipped(self):
        return True


class Delegate(AppKit.NSObject):
    """Window and text-field delegate forwarding to optional Python callables.

    `should_close() -> bool` (default True), `will_close()`,
    `text_changed(notification)` (a text field or NSTextView edit),
    `text_did_end(notification)` (an NSTextView losing focus after an edit)
    and `became_key()` (the window gained focus).
    """

    def __new__(cls, should_close=None, will_close=None, text_changed=None, text_did_end=None, became_key=None):
        delegate = cls.alloc().init()
        delegate._should_close = should_close
        delegate._will_close = will_close
        delegate._text_changed = text_changed
        delegate._text_did_end = text_did_end
        delegate._became_key = became_key
        return delegate

    def windowDidBecomeKey_(self, _notification):
        if self._became_key is not None:
            self._became_key()

    def windowShouldClose_(self, _sender):
        return True if self._should_close is None else bool(self._should_close())

    def windowWillClose_(self, _notification):
        if self._will_close is not None:
            self._will_close()

    def controlTextDidChange_(self, notification):
        if self._text_changed is not None:
            self._text_changed(notification)

    def textDidChange_(self, notification):
        if self._text_changed is not None:
            self._text_changed(notification)

    def textDidEndEditing_(self, notification):
        if self._text_did_end is not None:
            self._text_did_end(notification)


def _target(fn: Callable, owner_targets: list) -> ActionTarget:
    target = ActionTarget(fn)
    owner_targets.append(target)
    return target


# --- named sizes (design language, Typography and Spacing) -----------------------

POPUP_HEIGHT = 26
HELP_FONT_SIZE = 11
SECTION_SPACING = 20
SETTINGS_WINDOW_SIZE = (780, 560)


# --- control factories ---------------------------------------------------------


def label(text: str, size: float = 13, bold: bool = False, secondary: bool = False):
    field = AppKit.NSTextField.labelWithString_(text)
    field.setFont_(AppKit.NSFont.boldSystemFontOfSize_(size) if bold else AppKit.NSFont.systemFontOfSize_(size))
    if secondary:
        field.setTextColor_(AppKit.NSColor.secondaryLabelColor())
    return field


def button(title: str, fn: Callable, owner_targets: list):
    return AppKit.NSButton.buttonWithTitle_target_action_(title, _target(fn, owner_targets), "perform:")


def glass_button(title: str, fn: Callable, owner_targets: list):
    """A push button floating over content, tinted with the accent: the glass
    bezel on macOS 26+, else the standard rounded one."""
    view = button(title, fn, owner_targets)
    if has_glass():
        view.setBezelStyle_(getattr(AppKit, "NSBezelStyleGlass", 16))
    view.setBezelColor_(AppKit.NSColor.controlAccentColor())
    return view


def text_field(placeholder: str = "", delegate: Delegate | None = None):
    field = AppKit.NSTextField.textFieldWithString_("")
    if placeholder:
        field.setPlaceholderString_(placeholder)
    if delegate is not None:
        field.setDelegate_(delegate)
    return field


def popup(items, fn: Callable | None, owner_targets: list, width: float, pulls_down: bool = False):
    """An NSPopUpButton `width` wide. `items` is a list of (title,
    represented_object), None for a separator; `fn(popup)` runs on a pick.
    `fn` None leaves the action unset (a pull-down whose items have their own)."""
    view = AppKit.NSPopUpButton.alloc().initWithFrame_pullsDown_(AppKit.NSMakeRect(0, 0, width, POPUP_HEIGHT), pulls_down)
    for item in items:
        if item is None:
            view.menu().addItem_(AppKit.NSMenuItem.separatorItem())
            continue
        title, represented = item
        view.addItemWithTitle_(title)
        view.lastItem().setRepresentedObject_(represented)
    if fn is not None:
        view.setTarget_(_target(fn, owner_targets))
        view.setAction_("perform:")
    return view


def scroll_view(document_view, min_height: float, width: float | None = None, bordered: bool = True):
    """A scroll view around `document_view`, at least `min_height` tall and
    stretching vertically (lowest hugging), `width` wide when given."""
    scroll = AppKit.NSScrollView.alloc().init()
    scroll.setDocumentView_(document_view)
    scroll.setHasVerticalScroller_(True)
    if bordered:
        scroll.setBorderType_(AppKit.NSBezelBorder)
    scroll.setTranslatesAutoresizingMaskIntoConstraints_(False)
    scroll.heightAnchor().constraintGreaterThanOrEqualToConstant_(min_height).setActive_(True)
    scroll.setContentHuggingPriority_forOrientation_(1, AppKit.NSLayoutConstraintOrientationVertical)
    if width is not None:
        scroll.widthAnchor().constraintEqualToConstant_(width).setActive_(True)
    return scroll


def checkbox(title: str, fn: Callable, owner_targets: list):
    return AppKit.NSButton.checkboxWithTitle_target_action_(title, _target(fn, owner_targets), "perform:")


def radio(title: str, fn: Callable, owner_targets: list):
    # Radios sharing a superview and action are grouped by AppKit.
    return AppKit.NSButton.radioButtonWithTitle_target_action_(title, _target(fn, owner_targets), "perform:")


def symbol(name: str, size: float = 16, description: str | None = None):
    """An SF Symbol image at `size` points, or None if the system lacks it."""
    image = AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(name, description)
    if image is None:
        return None
    config = AppKit.NSImageSymbolConfiguration.configurationWithPointSize_weight_(size, AppKit.NSFontWeightRegular)
    return image.imageWithSymbolConfiguration_(config)


# --- glass (snoozy design language, Materials) ----------------------------------

# Before macOS 26 there's no Liquid Glass: the HUD material gets this tint
# (windowBackgroundColor at 0.85 − 0.7 × 0.6, the design language's default).
FALLBACK_TINT_ALPHA = 0.43


SWATCH = 22  # a swatch's side, ring included


class Swatch(AppKit.NSView):
    """A round swatch for one choice, ringed when selected. `paint(oval)`
    fills the circle (an NSBezierPath, the swatch inset 3 pt) on each draw,
    so a dynamic colour follows the appearance; a click calls
    `on_pick(value)`."""

    def initWithValue_tooltip_paint_onPick_(self, value, tooltip, paint, on_pick):
        self = objc.super(Swatch, self).initWithFrame_(AppKit.NSMakeRect(0, 0, SWATCH, SWATCH))
        if self is None:
            return None
        self.value = value
        self._paint = paint
        self._on_pick = on_pick
        self._selected = False
        self.setToolTip_(tooltip)
        self.setTranslatesAutoresizingMaskIntoConstraints_(False)
        self.widthAnchor().constraintEqualToConstant_(SWATCH).setActive_(True)
        self.heightAnchor().constraintEqualToConstant_(SWATCH).setActive_(True)
        return self

    def setSelected_(self, selected):
        self._selected = bool(selected)
        self.setNeedsDisplay_(True)

    def drawRect_(self, _rect):
        self._paint(AppKit.NSBezierPath.bezierPathWithOvalInRect_(AppKit.NSInsetRect(self.bounds(), 3, 3)))
        if self._selected:
            AppKit.NSColor.labelColor().setStroke()
            ring = AppKit.NSBezierPath.bezierPathWithOvalInRect_(AppKit.NSInsetRect(self.bounds(), 1, 1))
            ring.setLineWidth_(1.5)
            ring.stroke()

    def mouseDown_(self, _event):
        self._on_pick(self.value)

    def acceptsFirstMouse_(self, _event):
        return True


def swatches(choices, paint: Callable, on_pick: Callable):
    """A horizontal row of Swatches and the list of them. `choices`:
    (value, tooltip) pairs; `paint(value, oval)` fills one."""
    views = [
        Swatch.alloc().initWithValue_tooltip_paint_onPick_(value, tip, lambda oval, v=value: paint(v, oval), on_pick)
        for value, tip in choices
    ]
    return stack(views, vertical=False, spacing=6), views


def select_swatch(views, value) -> None:
    """Ring the swatch for `value` and only it."""
    for view in views:
        view.setSelected_(view.value == value)


def glass_tint():
    """The fallback surface's tint (macOS 15–25 only; real glass is never tinted)."""
    return AppKit.NSColor.windowBackgroundColor().colorWithAlphaComponent_(FALLBACK_TINT_ALPHA)


def has_glass() -> bool:
    """Whether this macOS has Liquid Glass (NSGlassEffectView, macOS 26+)."""
    try:
        objc.lookUpClass("NSGlassEffectView")
    except objc.nosuchclass_error:
        return False
    return True


def glass_view(corner_radius: float, clear: bool = False):
    """A glass surface: an untinted NSGlassEffectView on macOS 26+, so the
    system draws real Liquid Glass and its look follows System Settings; else a
    HUD-material NSVisualEffectView under a tint view. `clear` picks the clear
    style (26+ only), for small floating surfaces. Put content in
    glass_content(view); call retint_glass(view) after the appearance changes."""
    frame = AppKit.NSMakeRect(0, 0, 100, 40)
    content = AppKit.NSView.alloc().initWithFrame_(frame)
    if has_glass():
        view = objc.lookUpClass("NSGlassEffectView").alloc().initWithFrame_(frame)
        view.setStyle_(1 if clear else 0)  # NSGlassEffectViewStyleClear / Regular
        view.setCornerRadius_(corner_radius)
        view.setContentView_(content)
    else:
        view = AppKit.NSVisualEffectView.alloc().initWithFrame_(frame)
        view.setMaterial_(AppKit.NSVisualEffectMaterialHUDWindow)
        view.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
        view.setState_(AppKit.NSVisualEffectStateActive)
        view.setWantsLayer_(True)
        view.layer().setCornerRadius_(corner_radius)
        view.layer().setMasksToBounds_(True)
        # The content view doubles as the tint layer.
        content.setWantsLayer_(True)
        content.setFrame_(view.bounds())
        content.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
        view.addSubview_(content)
    if not has_glass():
        retint_glass(view)
    return view


def glass_content(view):
    """The view to put a glass surface's content in."""
    if has_glass():
        return view.contentView()
    return view.subviews()[0]


def retint_glass(view) -> None:
    """Re-resolve the fallback surface's tint; real glass needs nothing."""
    if has_glass():
        return
    # A CGColor is fixed, so resolve the dynamic colour in the view's appearance.
    content = glass_content(view)

    def resolve():
        content.layer().setBackgroundColor_(glass_tint().CGColor())

    view.effectiveAppearance().performAsCurrentDrawingAppearance_(resolve)


# --- glass window shell (design language, Materials; macOS 26+ only) ---------------

SHELL_RADIUS = 16
SHELL_INSET = 8  # glass band around the content panel
SHELL_PANEL_RADIUS = SHELL_RADIUS - SHELL_INSET  # concentric with the window corner
SHELL_PANEL_ALPHA = 0.92  # windowBackgroundColor over the glass


def glass_shell(window, size) -> AppKit.NSView:
    """Make the whole of `window` one regular, untinted Liquid Glass view (like
    Quick Look) and return the view to lay its content out in. The window must
    have a full-size content view. Regular, not clear: it stays readable over
    text behind the window."""
    window.setOpaque_(False)
    window.setBackgroundColor_(AppKit.NSColor.clearColor())
    window.setHasShadow_(True)
    glass = objc.lookUpClass("NSGlassEffectView").alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, *size))
    glass.setStyle_(0)  # NSGlassEffectViewStyleRegular
    glass.setCornerRadius_(SHELL_RADIUS)
    root = AppKit.NSView.alloc().init()
    glass.setContentView_(root)
    window.setContentView_(glass)
    return root


def shell_panel():
    """The content panel inset over a glass window shell; put content in its
    contentView()."""
    box = AppKit.NSBox.alloc().init()
    box.setBoxType_(AppKit.NSBoxCustom)
    box.setTitlePosition_(AppKit.NSNoTitle)
    box.setBorderWidth_(0)
    box.setCornerRadius_(SHELL_PANEL_RADIUS)
    box.setContentViewMargins_((0, 0))
    box.setFillColor_(AppKit.NSColor.windowBackgroundColor().colorWithAlphaComponent_(SHELL_PANEL_ALPHA))
    return box


# --- Settings form groups (design language, Settings windows) --------------------

GROUP_RADIUS = 10
ROW_PADDING = 12
ROW_MIN_HEIGHT = 44


def _pin(view, container, inset: float = 0) -> None:
    view.setTranslatesAutoresizingMaskIntoConstraints_(False)
    view.leadingAnchor().constraintEqualToAnchor_constant_(container.leadingAnchor(), inset).setActive_(True)
    view.trailingAnchor().constraintEqualToAnchor_constant_(container.trailingAnchor(), -inset).setActive_(True)


def pin_edges(view, container, inset: float = 0) -> None:
    """Pin all four edges of `view` inside `container`, `inset` points in."""
    _pin(view, container, inset)
    view.topAnchor().constraintEqualToAnchor_constant_(container.topAnchor(), inset).setActive_(True)
    view.bottomAnchor().constraintEqualToAnchor_constant_(container.bottomAnchor(), -inset).setActive_(True)


def stack(views, vertical: bool = True, spacing: float = 8, fill: bool = False):
    """An NSStackView of `views`. `fill` (vertical only) stretches each to the full width."""
    view = AppKit.NSStackView.stackViewWithViews_(list(views))
    view.setOrientation_(
        AppKit.NSUserInterfaceLayoutOrientationVertical if vertical else AppKit.NSUserInterfaceLayoutOrientationHorizontal
    )
    view.setSpacing_(spacing)
    if vertical:
        view.setAlignment_(AppKit.NSLayoutAttributeLeading)
        if fill:
            for child in views:
                _pin(child, view)
    else:
        view.setAlignment_(AppKit.NSLayoutAttributeCenterY)
    return view


def row(title, *controls):
    """A form row: `title` (a string or a view) leading, `controls` trailing."""
    leading = label(title) if isinstance(title, str) else title
    spacer = AppKit.NSView.alloc().init()
    spacer.setContentHuggingPriority_forOrientation_(1, AppKit.NSLayoutConstraintOrientationHorizontal)
    leading.setContentCompressionResistancePriority_forOrientation_(250, AppKit.NSLayoutConstraintOrientationHorizontal)
    for control in controls:
        # A truncating value (a path, a key) gives way first, before the title.
        if isinstance(control, AppKit.NSTextField) and control.lineBreakMode() in (
            AppKit.NSLineBreakByTruncatingHead,
            AppKit.NSLineBreakByTruncatingMiddle,
            AppKit.NSLineBreakByTruncatingTail,
        ):
            control.setContentCompressionResistancePriority_forOrientation_(
                240, AppKit.NSLayoutConstraintOrientationHorizontal
            )
    return stack([leading, spacer, *controls], vertical=False, spacing=8)


def group(rows, heading: str | None = None, help: str | None = None):
    """A raised group box of `rows` (views), with an optional heading above
    and one line of help below: radius 10, controlBackgroundColor, a 0.5 pt
    separator-colour edge, hairlines between rows at least 44 pt high."""
    box = AppKit.NSBox.alloc().init()
    box.setBoxType_(AppKit.NSBoxCustom)
    box.setTitlePosition_(AppKit.NSNoTitle)
    box.setCornerRadius_(GROUP_RADIUS)
    box.setFillColor_(AppKit.NSColor.controlBackgroundColor())
    box.setBorderColor_(AppKit.NSColor.separatorColor())
    box.setBorderWidth_(0.5)
    box.setContentViewMargins_((0, 0))
    inner = []
    for i, view in enumerate(rows):
        if i:
            line = AppKit.NSBox.alloc().init()
            line.setBoxType_(AppKit.NSBoxSeparator)
            inner.append(line)
        holder = AppKit.NSView.alloc().init()
        holder.addSubview_(view)
        _pin(view, holder, ROW_PADDING)
        view.topAnchor().constraintEqualToAnchor_constant_(holder.topAnchor(), ROW_PADDING / 2).setActive_(True)
        view.bottomAnchor().constraintEqualToAnchor_constant_(holder.bottomAnchor(), -ROW_PADDING / 2).setActive_(True)
        view.centerYAnchor().constraintEqualToAnchor_(holder.centerYAnchor()).setActive_(True)
        holder.setTranslatesAutoresizingMaskIntoConstraints_(False)
        holder.heightAnchor().constraintGreaterThanOrEqualToConstant_(ROW_MIN_HEIGHT).setActive_(True)
        inner.append(holder)
    column = stack(inner, spacing=0)
    for view in inner:
        _pin(view, column, ROW_PADDING if isinstance(view, AppKit.NSBox) else 0)
    box.contentView().addSubview_(column)
    content = box.contentView()
    _pin(column, content)
    column.topAnchor().constraintEqualToAnchor_(content.topAnchor()).setActive_(True)
    column.bottomAnchor().constraintEqualToAnchor_(content.bottomAnchor()).setActive_(True)

    parts = []
    if heading:
        title = AppKit.NSTextField.labelWithString_(heading)
        title.setFont_(AppKit.NSFont.systemFontOfSize_weight_(13, AppKit.NSFontWeightSemibold))
        parts.append(title)
    parts.append(box)
    if help:
        note = label(help, size=HELP_FONT_SIZE, secondary=True)
        note.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        note.setMaximumNumberOfLines_(0)
        # Wrap to the group's width instead of setting it: at the default
        # (required-ish) resistance a long line widens the window for good.
        note.setContentCompressionResistancePriority_forOrientation_(
            AppKit.NSLayoutPriorityDefaultLow, AppKit.NSLayoutConstraintOrientationHorizontal
        )
        parts.append(note)
    outer = stack(parts, spacing=6)
    _pin(box, outer)
    if help:
        _pin(parts[-1], outer, 2)
    return outer


class _Disclosure(AppKit.NSStackView):
    """A disclosure() view; holds its toggle, content and callback."""


def disclosure(title: str, content_view, owner_targets: list, on_toggle: Callable[[bool], None] | None = None):
    """A disclosure triangle titled `title` above `content_view`, which stays
    hidden (and out of the layout) until expanded. `on_toggle(expanded)` runs
    on each click. Open or close it from code with set_expanded()."""
    view = _Disclosure.stackViewWithViews_([])
    view.setOrientation_(AppKit.NSUserInterfaceLayoutOrientationVertical)
    view.setAlignment_(AppKit.NSLayoutAttributeLeading)
    view.setSpacing_(8)

    def clicked(sender):
        # The triangle flips its own state; the title toggles the content.
        if sender is view._title:
            expanded = view._content.isHidden()
        else:
            expanded = view._toggle.state() == AppKit.NSControlStateValueOn
        set_expanded(view, expanded)
        if view._on_toggle is not None:
            view._on_toggle(expanded)

    toggle = AppKit.NSButton.alloc().init()
    toggle.setBezelStyle_(AppKit.NSBezelStyleDisclosure)
    toggle.setButtonType_(AppKit.NSButtonTypeOnOff)
    toggle.setTitle_("")
    toggle.setTarget_(_target(clicked, owner_targets))
    toggle.setAction_("perform:")
    heading = button(title, clicked, owner_targets)
    heading.setBordered_(False)
    heading.setFont_(AppKit.NSFont.systemFontOfSize_weight_(13, AppKit.NSFontWeightSemibold))
    view._toggle, view._title, view._content, view._on_toggle = toggle, heading, content_view, on_toggle
    view.addArrangedSubview_(stack([toggle, heading], vertical=False, spacing=4))
    view.addArrangedSubview_(content_view)
    _pin(content_view, view)
    content_view.setHidden_(True)
    return view


def set_expanded(view, expanded: bool) -> None:
    """Open or close a disclosure() view without calling its on_toggle."""
    view._toggle.setState_(AppKit.NSControlStateValueOn if expanded else AppKit.NSControlStateValueOff)
    view._content.setHidden_(not expanded)


def set_row_hidden(row_view, hidden: bool) -> None:
    """Hide or show one row of a group() together with its hairline (the one
    above it, or below for the first row)."""
    holder = row_view.superview()
    siblings = list(holder.superview().arrangedSubviews())
    index = siblings.index(holder)
    line = siblings[index - 1] if index > 0 else siblings[index + 1] if index + 1 < len(siblings) else None
    holder.setHidden_(hidden)
    if line is not None:
        line.setHidden_(hidden)


# --- modal panels ----------------------------------------------------------------


def alert(title: str, message: str) -> None:
    """A modal alert with an OK button."""
    panel = AppKit.NSAlert.alloc().init()
    panel.setMessageText_(title)
    panel.setInformativeText_(message)
    panel.runModal()


def ask_yes_no(
    title: str, message: str, yes_title: str = "Yes", no_title: str = "No", destructive: bool = False
) -> bool:
    """True when the first button is chosen. `destructive` marks it so."""
    alert = AppKit.NSAlert.alloc().init()
    alert.setMessageText_(title)
    alert.setInformativeText_(message)
    yes = alert.addButtonWithTitle_(yes_title)
    alert.addButtonWithTitle_(no_title)
    if destructive:
        yes.setHasDestructiveAction_(True)
    return alert.runModal() == AppKit.NSAlertFirstButtonReturn


def text_entry_alert(
    title: str, message: str, default: str = "", placeholder: str = "", ok_title: str = "OK", width: float = 300
) -> str | None:
    """Ask for one line of text; the stripped text, or None on cancel or empty."""
    panel = AppKit.NSAlert.alloc().init()
    panel.setMessageText_(title)
    panel.setInformativeText_(message)
    field = text_field(placeholder)
    field.setStringValue_(default)
    field.setFrame_(AppKit.NSMakeRect(0, 0, width, 24))
    panel.setAccessoryView_(field)
    panel.addButtonWithTitle_(ok_title)
    panel.addButtonWithTitle_("Cancel")
    panel.window().setInitialFirstResponder_(field)
    if panel.runModal() != AppKit.NSAlertFirstButtonReturn:
        return None
    return field.stringValue().strip() or None


def choose_path(directories: bool, initial_dir: str | None = None, extensions: list[str] | None = None) -> str | None:
    panel = AppKit.NSOpenPanel.openPanel()
    panel.setCanChooseFiles_(not directories)
    panel.setCanChooseDirectories_(directories)
    panel.setAllowsMultipleSelection_(False)
    if directories:
        panel.setCanCreateDirectories_(True)
    if initial_dir:
        panel.setDirectoryURL_(Foundation.NSURL.fileURLWithPath_(initial_dir))
    if extensions and not directories:
        # Deprecated but working; allowedContentTypes would need the
        # UniformTypeIdentifiers wrapper.
        panel.setAllowedFileTypes_(extensions)
    if panel.runModal() != AppKit.NSModalResponseOK:
        return None
    url = panel.URL()
    return url.path() if url is not None else None


def save_path(name: str, extension: str | None = None) -> str | None:
    """Ask where to save a new file, suggesting `name`; None if cancelled."""
    panel = AppKit.NSSavePanel.savePanel()
    panel.setNameFieldStringValue_(name)
    panel.setCanCreateDirectories_(True)
    if extension:
        # Deprecated but working, as in choose_path.
        panel.setAllowedFileTypes_([extension])
    if panel.runModal() != AppKit.NSModalResponseOK:
        return None
    url = panel.URL()
    return url.path() if url is not None else None


# --- timers and app state -----------------------------------------------------------


class Repeater:
    """Calls `fn()` every `interval` seconds on the main run loop.

    Registered in the common modes, so it keeps firing while a menu or modal
    alert is up.
    """

    def __init__(self, interval: float, fn: Callable[[], None]) -> None:
        self._interval = interval
        self._target = ActionTarget(lambda _timer: fn())
        self._timer = None

    def start(self) -> None:
        if self.is_running():
            return
        self._timer = Foundation.NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(
            self._interval, self._target, "perform:", None, True
        )
        Foundation.NSRunLoop.currentRunLoop().addTimer_forMode_(self._timer, Foundation.NSRunLoopCommonModes)

    def stop(self) -> None:
        if self._timer is not None:
            self._timer.invalidate()
            self._timer = None

    def is_running(self) -> bool:
        return self._timer is not None and self._timer.isValid()


def _menu_item(title: str, action: str | None, key: str, modifiers: int | None = None):
    item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, action, key)
    if modifiers is not None:
        item.setKeyEquivalentModifierMask_(modifiers)
    return item


def ensure_main_menu(app_name: str) -> None:
    """Install an app menu (Quit) and an Edit menu if there's no Edit menu.

    An accessory menu-bar app has no main menu, so text fields get no
    ⌘C/⌘V/⌘A/⌘Z without one. Idempotent: call it on every window show.
    """
    app = AppKit.NSApplication.sharedApplication()
    current = app.mainMenu()
    if current is not None and current.itemWithTitle_("Edit") is not None:
        return
    main = AppKit.NSMenu.alloc().initWithTitle_("")

    app_menu = AppKit.NSMenu.alloc().initWithTitle_(app_name)
    app_menu.addItem_(_menu_item(f"Quit {app_name}", "terminate:", "q"))
    app_item = AppKit.NSMenuItem.alloc().init()
    app_item.setSubmenu_(app_menu)
    main.addItem_(app_item)

    edit_menu = AppKit.NSMenu.alloc().initWithTitle_("Edit")
    shift_cmd = AppKit.NSEventModifierFlagShift | AppKit.NSEventModifierFlagCommand
    for title, action, key, modifiers in (
        ("Undo", "undo:", "z", None),
        ("Redo", "redo:", "z", shift_cmd),
        (None, None, "", None),
        ("Cut", "cut:", "x", None),
        ("Copy", "copy:", "c", None),
        ("Paste", "paste:", "v", None),
        ("Select All", "selectAll:", "a", None),
    ):
        if title is None:
            edit_menu.addItem_(AppKit.NSMenuItem.separatorItem())
        else:
            # Target nil: the action goes to the first responder.
            edit_menu.addItem_(_menu_item(title, action, key, modifiers))
    edit_item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Edit", None, "")
    edit_item.setSubmenu_(edit_menu)
    main.addItem_(edit_item)

    app.setMainMenu_(main)


def set_regular(on: bool) -> None:
    """Regular (Dock icon, Cmd-Tab, app menu) or accessory (menu bar only)."""
    policy = AppKit.NSApplicationActivationPolicyRegular if on else AppKit.NSApplicationActivationPolicyAccessory
    AppKit.NSApplication.sharedApplication().setActivationPolicy_(policy)


# Windows open in the menu-bar app (by id), so the Dock icon stays while any is.
_open_windows: set[int] = set()


def window_opened(window) -> None:
    """Record `window` as shown and switch to regular (Dock icon, app menu).

    Idempotent per window, so a show() on a window already open is fine.
    """
    _open_windows.add(id(window))
    set_regular(True)


def window_closed(window) -> None:
    """Record `window` as closed; back to menu-bar only when none is left."""
    _open_windows.discard(id(window))
    set_regular(bool(_open_windows))


def relaunch() -> None:
    """Start a fresh copy of this app bundle and quit this one.

    `open` passes no environment to the new process, so a SNOOZY_SCRIBE_HOME
    override is forwarded with `--env`. The short sleep lets this process
    exit first.
    """
    bundle_path = AppKit.NSBundle.mainBundle().bundlePath()
    command = ["open", "-n"]
    home = os.environ.get("SNOOZY_SCRIBE_HOME")
    if home:
        command += ["--env", f"SNOOZY_SCRIBE_HOME={home}"]
    command.append(bundle_path)
    subprocess.Popen(["/bin/sh", "-c", 'sleep 1; exec "$@"', "sh", *command], start_new_session=True)
    AppKit.NSApp.terminate_(None)
