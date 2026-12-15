"""The Settings window: a sidebar of sections and the selected one's content.

Sections follow the `Section` protocol. Each section's view is built once, on
first show, and kept across switches, so a section can keep state (a running
child process, a half-typed field) while another one is shown. `did_show()`
and `did_hide()` bracket the time a section is on screen, including the
window closing and reopening. A section's view is top-aligned at its own
height, unless the section sets `fills_height = True`: then it is at least
as tall as the panel, and its stretchable views take the extra height.

On macOS 26+ the whole window is regular Liquid Glass, like Quick Look: the
sidebar (the app's icon and name under the traffic lights, then the sections)
sits on the glass, and the section content is a full-height panel inset from
its edge. Before that, the shell is an NSSplitViewController with a system
sidebar (`NSSplitViewItem.sidebarWithViewController_`) in a full-size-content
window with a transparent titlebar. Main thread only.
"""

from __future__ import annotations

from typing import Protocol

import AppKit
import objc

from snoozy_scribe import cocoa_ui, feather, identity
from snoozy_scribe.feather_mark import MarkView

SIDEBAR_WIDTH = 200
SECTION_MARGIN = cocoa_ui.SECTION_SPACING
# Gap between a section's floating action button and its content at rest.
FLOATING_GAP = 8
ROW_HEIGHT = 28

# Glass shell (macOS 26+).
GLASS_STYLE = 0  # NSGlassEffectViewStyleRegular (1 = Clear: too see-through behind text)
WINDOW_RADIUS = 16
PANEL_INSET = 8  # glass band around the content panel
PANEL_RADIUS = WINDOW_RADIUS - PANEL_INSET  # concentric with the window corner
PANEL_ALPHA = 0.92  # windowBackgroundColor over the glass
GLASS_TINT = 0.0  # alpha of a windowBackgroundColor tint on the glass (0 = none)
TITLEBAR_HEIGHT = 40  # clears the traffic lights
SIDEBAR_PADDING = 10  # sidebar content from the glass edge
HEADER_HEIGHT = 36  # app icon and name above the sections
HEADER_MARK = 18  # the feather's side in the header (the menu-bar glyph's size)
SELECTION_ALPHA = 0.1  # labelColor wash behind the selected row


class Section(Protocol):
    title: str
    symbol: str  # SF Symbol name

    def build(self) -> AppKit.NSView:
        """The section's content, built once on first show."""

    def did_show(self) -> None: ...

    def did_hide(self) -> None: ...

    # Optional: `fills_height = True` stretches the view to the panel's height.
    # Optional: `reveal(anchor)` scrolls the part named `anchor` into view;
    # SettingsWindow.show(title, anchor) calls it when the section has it.
    # Optional: `floating_action = (title, fn)` floats an accent glass button,
    # centred at the panel's top, while the section shows; content scrolls
    # under it.


def _panel():
    """The inset content panel over the glass."""
    box = AppKit.NSBox.alloc().init()
    box.setBoxType_(AppKit.NSBoxCustom)
    box.setTitlePosition_(AppKit.NSNoTitle)
    box.setBorderWidth_(0)
    box.setCornerRadius_(PANEL_RADIUS)
    box.setContentViewMargins_((0, 0))
    box.setFillColor_(AppKit.NSColor.windowBackgroundColor().colorWithAlphaComponent_(PANEL_ALPHA))
    return box


class _RowView(AppKit.NSTableRowView):
    """A quiet selection for the glass sidebar: a labelColor wash, not the
    emphasized accent pill, so row text keeps its normal colours."""

    def isEmphasized(self):
        return False

    def drawSelectionInRect_(self, _rect):
        path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            AppKit.NSInsetRect(self.bounds(), 2, 1), 6, 6
        )
        AppKit.NSColor.labelColor().colorWithAlphaComponent_(SELECTION_ALPHA).setFill()
        path.fill()


class _Sidebar(AppKit.NSObject):
    """Data source and delegate for the sidebar table."""

    def initWithOwner_(self, owner):
        self = objc.super(_Sidebar, self).init()
        if self is None:
            return None
        self._owner = owner
        return self

    def numberOfRowsInTableView_(self, _table):
        return len(self._owner._sections)

    def tableView_viewForTableColumn_row_(self, table, _column, row):
        section = self._owner._sections[row]
        cell = table.makeViewWithIdentifier_owner_("section", self)
        if cell is None:
            cell = AppKit.NSTableCellView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, SIDEBAR_WIDTH, ROW_HEIGHT))
            cell.setIdentifier_("section")
            image = AppKit.NSImageView.alloc().init()
            text = AppKit.NSTextField.labelWithString_("")
            text.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
            for view in (image, text):
                view.setTranslatesAutoresizingMaskIntoConstraints_(False)
                cell.addSubview_(view)
            cell.setImageView_(image)
            cell.setTextField_(text)
            image.leadingAnchor().constraintEqualToAnchor_constant_(cell.leadingAnchor(), 6).setActive_(True)
            image.centerYAnchor().constraintEqualToAnchor_(cell.centerYAnchor()).setActive_(True)
            image.widthAnchor().constraintEqualToConstant_(20).setActive_(True)
            text.leadingAnchor().constraintEqualToAnchor_constant_(image.trailingAnchor(), 8).setActive_(True)
            text.trailingAnchor().constraintEqualToAnchor_constant_(cell.trailingAnchor(), -6).setActive_(True)
            text.centerYAnchor().constraintEqualToAnchor_(cell.centerYAnchor()).setActive_(True)
        cell.imageView().setImage_(cocoa_ui.symbol(section.symbol, 15, section.title))
        # Sidebar symbols in the accent (design language, Iconography).
        cell.imageView().setContentTintColor_(AppKit.NSColor.controlAccentColor())
        cell.textField().setStringValue_(section.title)
        return cell

    def tableView_rowViewForRow_(self, _table, _row):
        if not cocoa_ui.has_glass():
            return None  # the system sidebar's own selection
        return _RowView.alloc().init()

    def tableViewSelectionDidChange_(self, _notification):
        self._owner._selection_changed()


class SettingsWindow:
    def __init__(self, sections: list[Section], appearance=None) -> None:
        """`appearance` (AppearanceSettings) colours the header's feather;
        without it the feather is Native."""
        if not sections:
            raise ValueError("SettingsWindow needs at least one section")
        self._sections = list(sections)
        self._appearance = appearance
        # Per section: its scroll view once built.
        self._views: dict[int, AppKit.NSView] = {}
        self._current: int | None = None
        self._showing = False  # whether the current section has had did_show
        self._window = None
        self._targets: list = []

    # --- public --------------------------------------------------------------

    def show(self, title: str | None = None, anchor: str | None = None) -> None:
        """Open on the section named `title`, else the last shown, else the
        first, scrolled to its part named `anchor` (see Section)."""
        AppKit.NSApplication.sharedApplication()
        if self._window is None:
            self._build()
        index = self._current if self._current is not None else 0
        if title is not None:
            index = next((i for i, s in enumerate(self._sections) if s.title == title), index)
        cocoa_ui.ensure_main_menu(identity.APP_NAME)
        cocoa_ui.window_opened(self)
        self._select(index)
        self._table.selectRowIndexes_byExtendingSelection_(AppKit.NSIndexSet.indexSetWithIndex_(index), False)
        reveal = getattr(self._sections[index], "reveal", None)
        if anchor is not None and reveal is not None:
            reveal(anchor)
        if self._window.isMiniaturized():
            self._window.deminiaturize_(None)
        AppKit.NSApp.activateIgnoringOtherApps_(True)
        self._window.makeKeyAndOrderFront_(None)

    @property
    def visible(self) -> bool:
        return self._window is not None and self._window.isVisible()

    # --- build ---------------------------------------------------------------

    def _build(self) -> None:
        style = (
            AppKit.NSWindowStyleMaskTitled
            | AppKit.NSWindowStyleMaskClosable
            | AppKit.NSWindowStyleMaskMiniaturizable
            | AppKit.NSWindowStyleMaskResizable
            | AppKit.NSWindowStyleMaskFullSizeContentView
        )
        window = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            AppKit.NSMakeRect(0, 0, *cocoa_ui.SETTINGS_WINDOW_SIZE), style, AppKit.NSBackingStoreBuffered, False
        )
        window.setTitle_(f"{identity.APP_NAME} Settings")
        window.setTitlebarAppearsTransparent_(True)
        window.setReleasedWhenClosed_(False)
        window.setContentMinSize_((720, 480))

        table = AppKit.NSTableView.alloc().init()
        table.setStyle_(AppKit.NSTableViewStyleSourceList)
        table.setHeaderView_(None)
        table.setRowHeight_(ROW_HEIGHT)
        column = AppKit.NSTableColumn.alloc().initWithIdentifier_("section")
        table.addTableColumn_(column)
        self._sidebar = _Sidebar.alloc().initWithOwner_(self)
        table.setDataSource_(self._sidebar)
        table.setDelegate_(self._sidebar)
        self._table = table
        scroll = AppKit.NSScrollView.alloc().init()
        scroll.setDocumentView_(table)
        scroll.setDrawsBackground_(False)
        scroll.setHasVerticalScroller_(True)
        scroll.setAutohidesScrollers_(True)
        if cocoa_ui.has_glass():
            self._build_glass(window, scroll)
        else:
            self._build_split(window, scroll)
        window.center()

        self._delegate = cocoa_ui.Delegate(will_close=self._will_close)
        window.setDelegate_(self._delegate)
        self._window = window
        table.reloadData()

    def _build_split(self, window, scroll) -> None:
        # The system draws the sidebar's material; nothing is layered over it.
        sidebar_vc = AppKit.NSViewController.alloc().init()
        sidebar_vc.setView_(scroll)

        self._content = AppKit.NSView.alloc().init()
        content_vc = AppKit.NSViewController.alloc().init()
        content_vc.setView_(self._content)

        split = AppKit.NSSplitViewController.alloc().init()
        sidebar_item = AppKit.NSSplitViewItem.sidebarWithViewController_(sidebar_vc)
        sidebar_item.setMinimumThickness_(SIDEBAR_WIDTH)
        sidebar_item.setMaximumThickness_(SIDEBAR_WIDTH + 60)
        sidebar_item.setCanCollapse_(False)
        split.addSplitViewItem_(sidebar_item)
        split.addSplitViewItem_(AppKit.NSSplitViewItem.splitViewItemWithViewController_(content_vc))
        self._split = split
        window.setContentViewController_(split)
        # An empty unified toolbar puts the title over the content and lets
        # the system draw the sidebar full height.
        toolbar = AppKit.NSToolbar.alloc().initWithIdentifier_("settings")
        toolbar.setDisplayMode_(AppKit.NSToolbarDisplayModeIconOnly)
        window.setToolbar_(toolbar)
        window.setToolbarStyle_(AppKit.NSWindowToolbarStyleUnified)
        window.setContentSize_(cocoa_ui.SETTINGS_WINDOW_SIZE)

    def _build_glass(self, window, scroll) -> None:
        """The whole window is Liquid Glass (like Quick Look). The sidebar sits
        on it: the app's icon and name under the traffic lights, then the
        sections. The section content is a full-height panel inset from the
        glass edge."""
        window.setOpaque_(False)
        window.setBackgroundColor_(AppKit.NSColor.clearColor())
        window.setHasShadow_(True)
        # The header names the app; the title stays for the Window menu.
        window.setTitleVisibility_(AppKit.NSWindowTitleHidden)
        self._table.setBackgroundColor_(AppKit.NSColor.clearColor())

        glass = objc.lookUpClass("NSGlassEffectView").alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, *cocoa_ui.SETTINGS_WINDOW_SIZE))
        glass.setStyle_(GLASS_STYLE)
        glass.setCornerRadius_(WINDOW_RADIUS)
        if GLASS_TINT:
            glass.setTintColor_(AppKit.NSColor.windowBackgroundColor().colorWithAlphaComponent_(GLASS_TINT))
        root = AppKit.NSView.alloc().init()
        glass.setContentView_(root)

        header = self._sidebar_header()
        panel = _panel()
        self._content = panel.contentView()
        for view in (header, scroll, panel):
            view.setTranslatesAutoresizingMaskIntoConstraints_(False)
            root.addSubview_(view)
        for a, b, k in (
            (header.leadingAnchor(), root.leadingAnchor(), SIDEBAR_PADDING + 6),
            (header.topAnchor(), root.topAnchor(), TITLEBAR_HEIGHT),
            (scroll.leadingAnchor(), root.leadingAnchor(), SIDEBAR_PADDING),
            (scroll.topAnchor(), header.bottomAnchor(), 0),
            (root.bottomAnchor(), scroll.bottomAnchor(), PANEL_INSET),
            (panel.leadingAnchor(), scroll.trailingAnchor(), SIDEBAR_PADDING),
            (panel.topAnchor(), root.topAnchor(), PANEL_INSET),
            (root.trailingAnchor(), panel.trailingAnchor(), PANEL_INSET),
            (root.bottomAnchor(), panel.bottomAnchor(), PANEL_INSET),
        ):
            a.constraintEqualToAnchor_constant_(b, k).setActive_(True)
        header.heightAnchor().constraintEqualToConstant_(HEADER_HEIGHT).setActive_(True)
        header.trailingAnchor().constraintLessThanOrEqualToAnchor_(scroll.trailingAnchor()).setActive_(True)
        scroll.widthAnchor().constraintEqualToConstant_(SIDEBAR_WIDTH - 2 * SIDEBAR_PADDING).setActive_(True)
        window.setContentView_(glass)
        window.setContentSize_(cocoa_ui.SETTINGS_WINDOW_SIZE)

    def _sidebar_header(self):
        """The app's mark (the feather, in the Appearance colourways) and name,
        under the traffic lights."""
        if self._appearance is not None:
            icon = MarkView.alloc().initWithAppearance_size_imageFor_(self._appearance, HEADER_MARK, feather.glyph)
        else:
            icon = AppKit.NSImageView.imageViewWithImage_(feather.glyph(feather.DEFAULT_COLOURWAY))
            icon.setContentTintColor_(AppKit.NSColor.labelColor())
        name = AppKit.NSTextField.labelWithString_(identity.APP_NAME)
        name.setFont_(AppKit.NSFont.systemFontOfSize_weight_(15, AppKit.NSFontWeightSemibold))
        name.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
        header = AppKit.NSStackView.stackViewWithViews_([icon, name])
        header.setOrientation_(AppKit.NSUserInterfaceLayoutOrientationHorizontal)
        header.setSpacing_(8)
        header.setAlignment_(AppKit.NSLayoutAttributeCenterY)
        return header

    def _section_view(self, index: int):
        """The section's view in a top-aligned, vertically scrolling container."""
        if index in self._views:
            return self._views[index]
        section = self._sections[index]
        view = section.build()
        action = getattr(section, "floating_action", None)
        floating = cocoa_ui.glass_button(action[0], lambda _s: action[1](), self._targets) if action else None
        # Room above the content for the floating button, so nothing sits under it at rest.
        top = SECTION_MARGIN + (floating.fittingSize().height + FLOATING_GAP if floating is not None else 0)
        doc = cocoa_ui.FlippedView.alloc().init()
        doc.setTranslatesAutoresizingMaskIntoConstraints_(False)
        view.setTranslatesAutoresizingMaskIntoConstraints_(False)
        doc.addSubview_(view)
        for a, b, c in (
            (view.leadingAnchor(), doc.leadingAnchor(), SECTION_MARGIN),
            (view.topAnchor(), doc.topAnchor(), top),
            (doc.trailingAnchor(), view.trailingAnchor(), SECTION_MARGIN),
            (doc.bottomAnchor(), view.bottomAnchor(), SECTION_MARGIN),
        ):
            a.constraintEqualToAnchor_constant_(b, c).setActive_(True)
        scroll = AppKit.NSScrollView.alloc().initWithFrame_(self._content.bounds())
        scroll.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
        scroll.setHasVerticalScroller_(True)
        scroll.setAutohidesScrollers_(True)
        scroll.setDrawsBackground_(False)
        scroll.setAutomaticallyAdjustsContentInsets_(True)
        scroll.setDocumentView_(doc)
        clip = scroll.contentView()
        doc.leadingAnchor().constraintEqualToAnchor_(clip.leadingAnchor()).setActive_(True)
        doc.trailingAnchor().constraintEqualToAnchor_(clip.trailingAnchor()).setActive_(True)
        doc.topAnchor().constraintEqualToAnchor_(clip.topAnchor()).setActive_(True)
        if getattr(self._sections[index], "fills_height", False):
            # The margins are inside doc, so the view gets the extra height.
            doc.heightAnchor().constraintGreaterThanOrEqualToAnchor_(clip.heightAnchor()).setActive_(True)
        holder = scroll
        if floating is not None:
            holder = AppKit.NSView.alloc().initWithFrame_(self._content.bounds())
            holder.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
            scroll.setFrame_(holder.bounds())
            holder.addSubview_(scroll)
            floating.setTranslatesAutoresizingMaskIntoConstraints_(False)
            holder.addSubview_(floating)
            guide = holder.safeAreaLayoutGuide()
            floating.topAnchor().constraintEqualToAnchor_constant_(guide.topAnchor(), SECTION_MARGIN).setActive_(True)
            floating.centerXAnchor().constraintEqualToAnchor_(guide.centerXAnchor()).setActive_(True)
        holder.setHidden_(True)
        self._content.addSubview_(holder)
        self._views[index] = holder
        return holder

    # --- switching -------------------------------------------------------------

    def _selection_changed(self) -> None:
        row = self._table.selectedRow()
        if row >= 0:
            self._select(row)
        elif self._current is not None:
            # Clicking empty space clears the selection; keep the section.
            self._table.selectRowIndexes_byExtendingSelection_(
                AppKit.NSIndexSet.indexSetWithIndex_(self._current), False
            )

    def _select(self, index: int) -> None:
        if index == self._current and self._showing:
            return
        if self._current is not None and index != self._current:
            self._hide_current()
        view = self._section_view(index)
        self._current = index
        view.setHidden_(False)
        self._window.setTitle_(self._sections[index].title)
        self._showing = True
        self._sections[index].did_show()

    def _end_editing(self) -> None:
        """Commit a field being edited (a number or list field saves when
        editing ends) before its section hides or the window closes."""
        self._window.makeFirstResponder_(None)

    def _hide_current(self) -> None:
        if self._current is None:
            return
        self._end_editing()
        self._views[self._current].setHidden_(True)
        if self._showing:
            self._showing = False
            self._sections[self._current].did_hide()

    def _will_close(self) -> None:
        self._end_editing()
        if self._current is not None and self._showing:
            self._showing = False
            self._sections[self._current].did_hide()
        cocoa_ui.window_closed(self)
