"""The Settings window: a sidebar of sections and the selected one's content.

Sections follow the `Section` protocol. Each section's view is built once, on
first show, and kept across switches, so a section can keep state (a running
child process, a half-typed field) while another one is shown. `did_show()`
and `did_hide()` bracket the time a section is on screen, including the
window closing and reopening.

The shell is an NSSplitViewController whose sidebar item comes from
`NSSplitViewItem.sidebarWithViewController_`, in a full-size-content window
with a transparent titlebar: macOS 26+ draws the sidebar as floating Liquid
Glass, earlier releases as the standard translucent sidebar. Main thread only.
"""

from __future__ import annotations

from typing import Protocol

import AppKit
import objc

from snoozy_scribe import cocoa_ui, identity

SIDEBAR_WIDTH = 200
SECTION_MARGIN = 20
ROW_HEIGHT = 28


class Section(Protocol):
    title: str
    symbol: str  # SF Symbol name

    def build(self) -> AppKit.NSView:
        """The section's content, built once on first show."""

    def did_show(self) -> None: ...

    def did_hide(self) -> None: ...


class _FlippedView(AppKit.NSView):
    """A document view that lays out from the top."""

    def isFlipped(self):
        return True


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

    def tableViewSelectionDidChange_(self, _notification):
        self._owner._selection_changed()


class SettingsWindow:
    def __init__(self, sections: list[Section]) -> None:
        if not sections:
            raise ValueError("SettingsWindow needs at least one section")
        self._sections = list(sections)
        # Per section: its scroll view once built.
        self._views: dict[int, AppKit.NSView] = {}
        self._current: int | None = None
        self._showing = False  # whether the current section has had did_show
        self._window = None
        self._targets: list = []

    # --- public --------------------------------------------------------------

    def show(self, title: str | None = None) -> None:
        """Open on the section named `title`, else the last shown, else the first."""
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
        if self._window.isMiniaturized():
            self._window.deminiaturize_(None)
        AppKit.NSApp.activateIgnoringOtherApps_(True)
        self._window.makeKeyAndOrderFront_(None)

    def retint(self) -> None:
        """Re-apply the Glass setting to the sidebar (call after it changes)."""
        if self._window is not None:
            cocoa_ui.retint_glass(self._sidebar_glass)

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
            AppKit.NSMakeRect(0, 0, 780, 560), style, AppKit.NSBackingStoreBuffered, False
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
        # The system sidebar takes no tint, so a glass surface behind the
        # table carries the Glass setting (cocoa_ui.glass_tint()).
        sidebar = AppKit.NSView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, SIDEBAR_WIDTH, 500))
        self._sidebar_glass = cocoa_ui.glass_view(0)
        for view in (self._sidebar_glass, scroll):
            view.setFrame_(sidebar.bounds())
            view.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
            sidebar.addSubview_(view)
        sidebar_vc = AppKit.NSViewController.alloc().init()
        sidebar_vc.setView_(sidebar)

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
        # the system draw the sidebar full height (floating glass on 26+).
        toolbar = AppKit.NSToolbar.alloc().initWithIdentifier_("settings")
        toolbar.setDisplayMode_(AppKit.NSToolbarDisplayModeIconOnly)
        window.setToolbar_(toolbar)
        window.setToolbarStyle_(AppKit.NSWindowToolbarStyleUnified)
        window.setContentSize_((780, 560))
        window.center()

        self._delegate = cocoa_ui.Delegate(will_close=self._will_close)
        window.setDelegate_(self._delegate)
        self._window = window
        table.reloadData()

    def _section_view(self, index: int):
        """The section's view in a top-aligned, vertically scrolling container."""
        if index in self._views:
            return self._views[index]
        view = self._sections[index].build()
        doc = _FlippedView.alloc().init()
        doc.setTranslatesAutoresizingMaskIntoConstraints_(False)
        view.setTranslatesAutoresizingMaskIntoConstraints_(False)
        doc.addSubview_(view)
        for a, b, c in (
            (view.leadingAnchor(), doc.leadingAnchor(), SECTION_MARGIN),
            (view.topAnchor(), doc.topAnchor(), SECTION_MARGIN),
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
        scroll.setHidden_(True)
        self._content.addSubview_(scroll)
        self._views[index] = scroll
        return scroll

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

    def _hide_current(self) -> None:
        if self._current is None:
            return
        self._views[self._current].setHidden_(True)
        if self._showing:
            self._showing = False
            self._sections[self._current].did_hide()

    def _will_close(self) -> None:
        if self._current is not None and self._showing:
            self._showing = False
            self._sections[self._current].did_hide()
        cocoa_ui.window_closed(self)
