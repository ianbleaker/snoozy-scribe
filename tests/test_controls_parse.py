"""settings_sections/controls.parse_lines: one list entry per line."""

from snoozy_scribe.settings_sections.controls import parse_lines


def test_blank_is_empty_list():
    assert parse_lines("") == []


def test_whitespace_only_lines_dropped():
    assert parse_lines("um\n   \n\t\nuh") == ["um", "uh"]


def test_entries_stripped_order_and_duplicates_kept():
    assert parse_lines("  b \na\nb") == ["b", "a", "b"]


def test_crlf():
    assert parse_lines("um\r\nuh\r\n") == ["um", "uh"]


def test_trailing_newline():
    assert parse_lines("www\\.\\S+\n") == [r"www\.\S+"]
