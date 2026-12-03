"""Settings › Vocabulary: create, rename and delete vocabularies, and edit
their categories and terms.

The files stay the storage (transcribe.py, Fix Last Dictation and Add
Selection use them, and people can still hand-edit them). Every committed
edit (end of editing, a popup change, + or −) changes the in-memory
VocabDocument and saves the whole file through vocabulary.save_document,
which only normalises blank lines. Before a save, the file's mtime is
compared with the one recorded at load or after the editor's own last save:
if something else changed the file, it is reloaded and the edit dropped,
never overwritten. Main thread only.
"""

from __future__ import annotations

import logging

import AppKit
import Foundation
import objc

from snoozy_scribe import cocoa_ui
from snoozy_scribe import vocabulary as vocab
from snoozy_scribe.settings_sections.model_picker import set_warning, warning_line

log = logging.getLogger(__name__)

LIST_WIDTH = 170
# The lists' minimum height; they grow to fill the panel (fills_height).
LIST_HEIGHT = 280
NEW_CATEGORY = "__new_category__"
NO_CATEGORY = "__no_category__"
FIELD_SUGGESTIONS = ["Tagline", "Player", "Description"]
TERM_COLUMN = "term"
SUMMARY_COLUMN = "summary"


VERTICAL = AppKit.NSLayoutConstraintOrientationVertical


def _stretch(stack) -> None:
    """Let a stack view grow vertically, its lowest-hugging view taking the room."""
    stack.setDistribution_(AppKit.NSStackViewDistributionFill)
    stack.setHuggingPriority_forOrientation_(1, VERTICAL)
    stack.setContentHuggingPriority_forOrientation_(1, VERTICAL)


def _scroll(view, width: float | None, height: float):
    """A bordered scroll view at least `height` tall, stretching vertically."""
    scroll = AppKit.NSScrollView.alloc().init()
    scroll.setDocumentView_(view)
    scroll.setHasVerticalScroller_(True)
    scroll.setBorderType_(AppKit.NSBezelBorder)
    scroll.setTranslatesAutoresizingMaskIntoConstraints_(False)
    scroll.heightAnchor().constraintGreaterThanOrEqualToConstant_(height).setActive_(True)
    scroll.setContentHuggingPriority_forOrientation_(1, VERTICAL)
    if width is not None:
        scroll.widthAnchor().constraintEqualToConstant_(width).setActive_(True)
    return scroll


def _ask_name(title: str, message: str, default: str = "") -> str | None:
    alert = AppKit.NSAlert.alloc().init()
    alert.setMessageText_(title)
    alert.setInformativeText_(message)
    field = cocoa_ui.text_field()
    field.setStringValue_(default)
    field.setFrame_(AppKit.NSMakeRect(0, 0, 280, 24))
    alert.setAccessoryView_(field)
    alert.addButtonWithTitle_("OK")
    alert.addButtonWithTitle_("Cancel")
    alert.window().setInitialFirstResponder_(field)
    if alert.runModal() != AppKit.NSAlertFirstButtonReturn:
        return None
    return field.stringValue().strip() or None


class _Node(AppKit.NSObject):
    """An outline item. AppKit compares items by pointer, so nodes are built
    once per reload and kept in Python."""

    def initWithCategory_term_(self, category, term):
        self = objc.super(_Node, self).init()
        if self is None:
            return None
        self.category = category
        self.term = term
        self.children = []
        return self


class _ListSource(AppKit.NSObject):
    def initWithOwner_(self, owner):
        self = objc.super(_ListSource, self).init()
        if self is None:
            return None
        self._owner = owner
        return self

    def numberOfRowsInTableView_(self, _table):
        return len(self._owner._names)

    def tableView_objectValueForTableColumn_row_(self, _table, _column, row):
        return self._owner._names[row]

    def tableViewSelectionDidChange_(self, _notification):
        self._owner._vocabulary_selected()


def _children(owner, item):
    return owner._nodes if item is None else item.children


class _OutlineSource(AppKit.NSObject):
    def initWithOwner_(self, owner):
        self = objc.super(_OutlineSource, self).init()
        if self is None:
            return None
        self._owner = owner
        return self

    def outlineView_numberOfChildrenOfItem_(self, _outline, item):
        return len(_children(self._owner, item))

    def outlineView_child_ofItem_(self, _outline, index, item):
        return _children(self._owner, item)[index]

    def outlineView_isItemExpandable_(self, _outline, item):
        return item.term is None

    def outlineView_isGroupItem_(self, _outline, item):
        return item.term is None

    def outlineView_objectValueForTableColumn_byItem_(self, _outline, column, item):
        if item.term is None:
            return item.category.name or "No category" if column.identifier() == TERM_COLUMN else ""
        if column.identifier() == TERM_COLUMN:
            return item.term.name
        fields = item.term.fields()
        return fields[0][2] if fields else ", ".join(item.term.misheard())

    def outlineView_shouldEditTableColumn_item_(self, _outline, _column, _item):
        return False

    def outlineViewSelectionDidChange_(self, _notification):
        self._owner._term_selected()


class VocabularySection:
    title = "Vocabulary"
    symbol = "book"
    # The lists grow to the panel's height (settings_window).
    fills_height = True

    def __init__(self) -> None:
        self._targets: list = []
        self._names: list[str] = []
        self._name: str | None = None  # the vocabulary shown
        self._doc: vocab.VocabDocument | None = None
        self._mtime: float | None = None
        self._nodes: list[_Node] = []
        self._selected: tuple[str | None, str | None] | None = None  # (category, term) names
        self._field_rows: list = []

    # --- build ---------------------------------------------------------------

    def build(self):
        t = self._targets
        self._list_source = _ListSource.alloc().initWithOwner_(self)
        self._list = AppKit.NSTableView.alloc().init()
        column = AppKit.NSTableColumn.alloc().initWithIdentifier_("name")
        column.setWidth_(LIST_WIDTH - 20)
        self._list.addTableColumn_(column)
        self._list.setHeaderView_(None)
        self._list.setDataSource_(self._list_source)
        self._list.setDelegate_(self._list_source)
        add = cocoa_ui.button("+", lambda _s: self._create(), t)
        add.setToolTip_("New vocabulary")
        remove = cocoa_ui.button("−", lambda _s: self._trash(), t)
        remove.setToolTip_("Move to Trash")
        self._more = AppKit.NSPopUpButton.alloc().initWithFrame_pullsDown_(AppKit.NSMakeRect(0, 0, 50, 26), True)
        self._more.addItemWithTitle_("⋯")
        for title, fn in (("Rename…", self._rename), ("Duplicate…", self._duplicate), ("Show File", self._show_file)):
            self._more.addItemWithTitle_(title)
            item = self._more.lastItem()
            target = cocoa_ui.ActionTarget(lambda _s, f=fn: f())
            t.append(target)
            item.setTarget_(target)
            item.setAction_("perform:")
        left = cocoa_ui.stack(
            [_scroll(self._list, LIST_WIDTH, LIST_HEIGHT), cocoa_ui.stack([add, remove, self._more], vertical=False, spacing=4)],
            spacing=6,
        )

        self._outline_source = _OutlineSource.alloc().initWithOwner_(self)
        self._outline = AppKit.NSOutlineView.alloc().init()
        for identifier, title, width in ((TERM_COLUMN, "Term", 180), (SUMMARY_COLUMN, "Summary", 220)):
            col = AppKit.NSTableColumn.alloc().initWithIdentifier_(identifier)
            col.headerCell().setStringValue_(title)
            col.setWidth_(width)
            self._outline.addTableColumn_(col)
            if identifier == TERM_COLUMN:
                self._outline.setOutlineTableColumn_(col)
        self._outline.setColumnAutoresizingStyle_(AppKit.NSTableViewLastColumnOnlyAutoresizingStyle)
        self._outline.setDataSource_(self._outline_source)
        self._outline.setDelegate_(self._outline_source)
        self._search = AppKit.NSSearchField.alloc().init()
        self._search.setPlaceholderString_("Search terms")
        self._search_delegate = cocoa_ui.Delegate(text_changed=lambda _n: self._reload_outline())
        self._search.setDelegate_(self._search_delegate)
        outline_scroll = _scroll(self._outline, None, LIST_HEIGHT - 32)
        add_term = cocoa_ui.button("+ Term", lambda _s: self._add_term(), t)
        add_category = cocoa_ui.button("+ Category", lambda _s: self._add_category(), t)
        right = cocoa_ui.stack(
            [self._search, outline_scroll, cocoa_ui.stack([add_term, add_category], vertical=False, spacing=6)],
            spacing=6,
        )
        for view in (self._search, outline_scroll):
            view.setTranslatesAutoresizingMaskIntoConstraints_(False)
            view.leadingAnchor().constraintEqualToAnchor_(right.leadingAnchor()).setActive_(True)
            view.trailingAnchor().constraintEqualToAnchor_(right.trailingAnchor()).setActive_(True)
        split = cocoa_ui.stack([left, right], vertical=False, spacing=12)
        split.setAlignment_(AppKit.NSLayoutAttributeTop)
        right.setContentHuggingPriority_forOrientation_(1, AppKit.NSLayoutConstraintOrientationHorizontal)
        # Both sides take split's full height; their lists take the stretch.
        for side in (left, right):
            _stretch(side)
            side.heightAnchor().constraintEqualToAnchor_(split.heightAnchor()).setActive_(True)
        _stretch(split)

        self._warning, self._warning_text = warning_line()
        self._error = cocoa_ui.label("", secondary=True)
        self._error.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        self._error.setMaximumNumberOfLines_(0)
        self._error.setSelectable_(True)
        self._error_box = cocoa_ui.group(
            [cocoa_ui.row(self._error, cocoa_ui.button("Show File", lambda _s: self._show_file(), t))],
            heading="This file can't be edited until it's fixed",
        )
        self._detail = cocoa_ui.stack([], spacing=8)
        self._detail_group = cocoa_ui.group([self._detail], heading="Term")
        column_views = [split, self._warning, self._error_box, self._detail_group]
        self._column = cocoa_ui.stack(column_views, spacing=12, fill=True)
        self._column.setDistribution_(AppKit.NSStackViewDistributionFill)
        self._reload_list()
        return self._column

    # --- shown / hidden ------------------------------------------------------

    def did_show(self) -> None:
        self._reload_list()
        if self._name is not None:
            self._load(self._name)

    def did_hide(self) -> None:
        pass

    # --- the vocabulary list --------------------------------------------------

    def _reload_list(self, select: str | None = None) -> None:
        self._names = vocab.list_vocabularies()
        self._list.reloadData()
        wanted = select or self._name
        if wanted not in self._names:
            wanted = self._names[0] if self._names else None
        if wanted is None:
            self._name = None
            self._show_document(None)
            return
        index = self._names.index(wanted)
        self._list.selectRowIndexes_byExtendingSelection_(AppKit.NSIndexSet.indexSetWithIndex_(index), False)
        if wanted != self._name or self._doc is None:
            self._load(wanted)

    def _vocabulary_selected(self) -> None:
        row = self._list.selectedRow()
        if 0 <= row < len(self._names) and self._names[row] != self._name:
            self._selected = None
            self._load(self._names[row])

    def _load(self, name: str) -> None:
        self._name = name
        path = vocab.vocabulary_path(name)
        try:
            self._mtime = path.stat().st_mtime
            self._doc = vocab.load_document(path)
            self._error.setStringValue_("")
        except (OSError, vocab.VocabularyParseError) as e:
            self._doc = None
            self._error.setStringValue_(str(e))
        self._show_document(self._doc)

    def _show_document(self, doc) -> None:
        broken = doc is None and self._name is not None
        self._error_box.setHidden_(not broken)
        self._reload_outline()
        self._show_detail()

    # --- the outline ------------------------------------------------------------

    def _matches(self, term: vocab.Term, query: str) -> bool:
        if not query:
            return True
        haystack = [term.name, *term.misheard(), *(value for _i, _l, value in term.fields())]
        return any(query in text.lower() for text in haystack)

    def _reload_outline(self) -> None:
        query = self._search.stringValue().strip().lower()
        self._nodes = []
        if self._doc is not None:
            for category in self._doc.categories:
                node = _Node.alloc().initWithCategory_term_(category, None)
                node.children = [
                    _Node.alloc().initWithCategory_term_(category, term)
                    for term in category.terms
                    if self._matches(term, query)
                ]
                if node.children or not query:
                    self._nodes.append(node)
        self._outline.reloadData()
        self._outline.expandItem_expandChildren_(None, True)
        self._restore_selection()

    def _restore_selection(self) -> None:
        if self._selected is None:
            return
        category, term = self._selected
        for node in self._nodes:
            candidates = [node] if term is None else node.children
            for item in candidates:
                if item.category.name == category and (item.term.name if item.term else None) == term:
                    row = self._outline.rowForItem_(item)
                    if row >= 0:
                        self._outline.selectRowIndexes_byExtendingSelection_(
                            AppKit.NSIndexSet.indexSetWithIndex_(row), False
                        )
                        self._outline.scrollRowToVisible_(row)
                    return

    def _term_selected(self) -> None:
        row = self._outline.selectedRow()
        item = self._outline.itemAtRow_(row) if row >= 0 else None
        if item is None:
            return
        self._selected = (item.category.name, item.term.name if item.term else None)
        self._show_detail()

    def _current(self) -> tuple[vocab.Category, vocab.Term | None] | None:
        if self._doc is None or self._selected is None:
            return None
        category_name, term_name = self._selected
        for category in self._doc.categories:
            if category.name != category_name:
                continue
            if term_name is None:
                return category, None
            for term in category.terms:
                if term.name == term_name:
                    return category, term
        return None

    # --- the detail form ----------------------------------------------------------

    def _clear_detail(self) -> None:
        for view in list(self._detail.arrangedSubviews()):
            self._detail.removeArrangedSubview_(view)
            view.removeFromSuperview()
        self._field_rows = []

    def _add_detail(self, view) -> None:
        self._detail.addArrangedSubview_(view)
        view.setTranslatesAutoresizingMaskIntoConstraints_(False)
        view.leadingAnchor().constraintEqualToAnchor_(self._detail.leadingAnchor()).setActive_(True)
        view.trailingAnchor().constraintEqualToAnchor_(self._detail.trailingAnchor()).setActive_(True)

    def _commit_field(self, field, fn) -> None:
        field.cell().setSendsActionOnEndEditing_(True)
        target = cocoa_ui.ActionTarget(lambda s: fn(str(s.stringValue())))
        self._targets.append(target)
        field.setTarget_(target)
        field.setAction_("perform:")

    def _show_detail(self) -> None:
        self._clear_detail()
        current = self._current()
        self._detail_group.setHidden_(self._doc is None)
        if current is None:
            message = "Select a term, or add one with + Term." if self._doc is not None else ""
            self._add_detail(cocoa_ui.row(cocoa_ui.label(message, secondary=True)))
            return
        category, term = current
        t = self._targets
        if term is None:
            name = cocoa_ui.text_field("Category name")
            name.setStringValue_(category.name or "")
            name.setEnabled_(category.name is not None)
            self._commit_field(name, self._rename_category)
            controls = [name]
            if not category.terms:
                controls.append(cocoa_ui.button("Delete Category", lambda _s: self._delete_category(), t))
            self._add_detail(cocoa_ui.row("Category", *controls))
            return

        name = cocoa_ui.text_field("Term")
        name.setStringValue_(term.name)
        self._commit_field(name, self._rename_term)
        self._add_detail(cocoa_ui.row("Term", name))

        popup = AppKit.NSPopUpButton.alloc().initWithFrame_pullsDown_(AppKit.NSMakeRect(0, 0, 220, 26), False)
        for other in self._doc.categories:
            popup.addItemWithTitle_(other.name or "No category")
            popup.lastItem().setRepresentedObject_(other.name if other.name is not None else NO_CATEGORY)
        popup.menu().addItem_(AppKit.NSMenuItem.separatorItem())
        popup.addItemWithTitle_("New Category…")
        popup.lastItem().setRepresentedObject_(NEW_CATEGORY)
        popup.selectItemAtIndex_(self._doc.categories.index(category))
        target = cocoa_ui.ActionTarget(lambda s: self._move_term(s.selectedItem().representedObject()))
        t.append(target)
        popup.setTarget_(target)
        popup.setAction_("perform:")
        self._add_detail(cocoa_ui.row("Category", popup))

        tokens = AppKit.NSTokenField.alloc().init()
        tokens.setObjectValue_(term.misheard())
        tokens.setPlaceholderString_("Variants, comma-separated; wrong -> right for a different spelling")
        tokens.cell().setSendsActionOnEndEditing_(True)
        token_target = cocoa_ui.ActionTarget(lambda s: self._set_misheard([str(x) for x in (s.objectValue() or [])]))
        t.append(token_target)
        tokens.setTarget_(token_target)
        tokens.setAction_("perform:")
        tokens.setTranslatesAutoresizingMaskIntoConstraints_(False)
        tokens.widthAnchor().constraintGreaterThanOrEqualToConstant_(320).setActive_(True)
        self._add_detail(cocoa_ui.row("Misheard as", tokens))

        for index, label, value in term.fields():
            combo = AppKit.NSComboBox.alloc().init()
            combo.addItemsWithObjectValues_(FIELD_SUGGESTIONS)
            combo.setStringValue_(label)
            combo.setTranslatesAutoresizingMaskIntoConstraints_(False)
            combo.widthAnchor().constraintEqualToConstant_(130).setActive_(True)
            self._commit_field(combo, lambda text, i=index: self._set_field(i, label=text))
            field = cocoa_ui.text_field("Value")
            field.setStringValue_(value)
            field.setTranslatesAutoresizingMaskIntoConstraints_(False)
            field.widthAnchor().constraintGreaterThanOrEqualToConstant_(260).setActive_(True)
            self._commit_field(field, lambda text, i=index: self._set_field(i, value=text))
            minus = cocoa_ui.button("−", lambda _s, i=index: self._remove_field(i), t)
            self._add_detail(cocoa_ui.row(combo, field, minus))

        add_field = cocoa_ui.button("+ Field", lambda _s: self._add_field(), t)
        delete = cocoa_ui.button("Delete Term…", lambda _s: self._delete_term(), t)
        self._add_detail(cocoa_ui.row(add_field, delete))

    # --- editing ---------------------------------------------------------------

    def _warn(self, message: str | None) -> None:
        set_warning(self._warning, self._warning_text, message)

    def _mutate(self, change, select: tuple[str | None, str | None] | None = None) -> bool:
        """Apply `change(doc)` and save. `change` may raise ValueError with a
        message to show. Returns whether it saved."""
        if self._doc is None or self._name is None:
            return False
        path = vocab.vocabulary_path(self._name)
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = None
        if mtime != self._mtime:
            self._load(self._name)
            self._warn("The file changed on disk, so it was reloaded.")
            return False
        try:
            change(self._doc)
            vocab.save_document(path, self._doc)
        except (ValueError, vocab.VocabularyParseError) as e:
            self._warn(str(e))
            self._load(self._name)  # back to what's on disk
            return False
        self._mtime = path.stat().st_mtime
        self._warn(None)
        if select is not None:
            self._selected = select
        self._reload_outline()
        self._show_detail()
        return True

    def _term_or_fail(self) -> tuple[vocab.Category, vocab.Term]:
        current = self._current()
        if current is None or current[1] is None:
            raise ValueError("No term selected.")
        return current  # type: ignore[return-value]

    def _rename_term(self, text: str) -> None:
        new = text.strip()
        current = self._current()
        if current is None or current[1] is None or new == current[1].name:
            return

        def change(doc):
            vocab.check_term_name(new)
            if doc.find(new) is not None:
                raise ValueError(f"{new} is already a term in this vocabulary.")
            self._term_or_fail()[1].name = new

        self._mutate(change, select=(current[0].name, new))

    def _move_term(self, target) -> None:
        category, term = self._term_or_fail()
        if target == NEW_CATEGORY:
            name = _ask_name("New Category", "A heading for a group of terms, such as Characters or Places.")
            if not name:
                self._show_detail()
                return
        else:
            name = None if target == NO_CATEGORY else target
        if name == category.name:
            return

        def change(doc):
            if name is not None:
                vocab.check_term_name(name)
            destination = next((c for c in doc.categories if c.name == name), None)
            if destination is None:
                destination = vocab.Category(name)
                doc.categories.append(destination)
            category.terms.remove(term)
            destination.terms.append(term)

        self._mutate(change, select=(name, term.name))

    def _set_misheard(self, items: list[str]) -> None:
        current = self._current()
        if current is None or current[1] is None or items == current[1].misheard():
            return

        def change(_doc):
            for item in items:
                vocab.check_variant(item)
            self._term_or_fail()[1].set_misheard(items)

        self._mutate(change)

    def _set_field(self, index: int, label: str | None = None, value: str | None = None) -> None:
        current = self._current()
        if current is None or current[1] is None:
            return
        old_label, old_value = current[1].bullets[index]
        new = (label.strip() if label is not None else old_label, value.strip() if value is not None else old_value)
        if new == (old_label, old_value):
            return

        def change(_doc):
            vocab.check_field(*new)
            self._term_or_fail()[1].bullets[index] = new

        self._mutate(change)

    def _add_field(self) -> None:
        def change(_doc):
            term = self._term_or_fail()[1]
            used = {label.lower() for label, _v in term.bullets}
            label = next((s for s in FIELD_SUGGESTIONS if s.lower() not in used), "Note")
            term.bullets.append((label, ""))

        self._mutate(change)

    def _remove_field(self, index: int) -> None:
        self._mutate(lambda _doc: self._term_or_fail()[1].bullets.pop(index))

    def _delete_term(self) -> None:
        category, term = self._term_or_fail()
        if not cocoa_ui.ask_yes_no(f"Delete {term.name}?", f"This removes {term.name} from {self._name}."):
            return
        self._mutate(lambda _doc: category.terms.remove(term), select=(category.name, None))

    def _add_term(self) -> None:
        if self._doc is None:
            return
        name = _ask_name("New Term", "The correct spelling, as it should appear in transcripts.")
        if not name:
            return
        current = self._current()
        category_name = current[0].name if current else vocab.INBOX_HEADING[len("## "):]

        def change(doc):
            vocab.check_term_name(name)
            if doc.find(name) is not None:
                raise ValueError(f"{name} is already a term in this vocabulary.")
            category = next((c for c in doc.categories if c.name == category_name), None)
            if category is None:
                category = vocab.Category(category_name)
                doc.categories.append(category)
            category.terms.append(vocab.Term(name))

        self._search.setStringValue_("")
        self._mutate(change, select=(category_name, name))

    def _add_category(self) -> None:
        if self._doc is None:
            return
        name = _ask_name("New Category", "A heading for a group of terms, such as Characters or Places.")
        if not name:
            return

        def change(doc):
            vocab.check_term_name(name)
            if any(c.name == name for c in doc.categories):
                raise ValueError(f"{name} is already a category.")
            doc.categories.append(vocab.Category(name))

        self._mutate(change, select=(name, None))

    def _rename_category(self, text: str) -> None:
        new = text.strip()
        current = self._current()
        if current is None or current[0].name is None or new == current[0].name:
            return

        def change(doc):
            vocab.check_term_name(new)
            if any(c.name == new for c in doc.categories):
                raise ValueError(f"{new} is already a category.")
            current[0].name = new

        self._mutate(change, select=(new, None))

    def _delete_category(self) -> None:
        current = self._current()
        if current is None or current[1] is not None or current[0].terms:
            return
        self._mutate(lambda doc: doc.categories.remove(current[0]), select=None)
        self._selected = None
        self._show_detail()

    # --- file actions -----------------------------------------------------------

    def _ask_vocabulary_name(self, title: str, default: str = "") -> str | None:
        name = _ask_name(title, "Letters, digits, spaces, - and _.", default)
        if not name:
            return None
        problem = vocab.valid_vocabulary_name(name)
        if problem is None and name in vocab.list_vocabularies():
            problem = f"{name} already exists."
        if problem:
            cocoa_ui.alert("Can't use that name", problem)
            return None
        return name

    def _create(self) -> None:
        name = self._ask_vocabulary_name("New Vocabulary")
        if not name:
            return
        try:
            vocab.create_vocabulary(name)
        except OSError as e:
            cocoa_ui.alert("Couldn't create the vocabulary", str(e))
            return
        self._selected = None
        self._reload_list(select=name)

    def _trash(self) -> None:
        if self._name is None:
            return
        if not cocoa_ui.ask_yes_no(
            f"Move {self._name} to the Trash?", "It stops being used for dictation and transcription."
        ):
            return
        try:
            vocab.trash_vocabulary(self._name)
        except OSError as e:
            cocoa_ui.alert("Couldn't move it to the Trash", str(e))
            return
        self._name = None
        self._doc = None
        self._selected = None
        self._reload_list()

    def _rename(self) -> None:
        if self._name is None:
            return
        name = self._ask_vocabulary_name("Rename Vocabulary", self._name)
        if not name:
            return
        try:
            vocab.rename_vocabulary(self._name, name)
        except OSError as e:
            cocoa_ui.alert("Couldn't rename it", str(e))
            return
        self._name = name
        self._reload_list(select=name)

    def _duplicate(self) -> None:
        if self._name is None:
            return
        name = self._ask_vocabulary_name("Duplicate Vocabulary", f"{self._name} copy")
        if not name:
            return
        try:
            vocab.duplicate_vocabulary(self._name, name)
        except (OSError, vocab.VocabularyParseError) as e:
            cocoa_ui.alert("Couldn't duplicate it", str(e))
            return
        self._selected = None
        self._reload_list(select=name)

    def _show_file(self) -> None:
        if self._name is None:
            return
        url = Foundation.NSURL.fileURLWithPath_(str(vocab.vocabulary_path(self._name)))
        AppKit.NSWorkspace.sharedWorkspace().activateFileViewerSelectingURLs_([url])
