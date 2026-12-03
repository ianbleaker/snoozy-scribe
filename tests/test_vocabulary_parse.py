"""vocabulary.parse_vocabulary on a synthetic file."""

import pytest

from snoozy_scribe.vocabulary import VocabularyParseError, parse_vocabulary

VOCAB = """# Test Vocabulary

## Places

### Captain Mira Holt
- Misheard as: Mirror Holt, Mir -> Mira, Myra
- Tagline: A ship's captain
- Player: Alice
- Description:

### Bare Term
"""


def test_parse_vocabulary(tmp_path):
    path = tmp_path / "test.md"
    path.write_text(VOCAB)
    assert parse_vocabulary(path) == {
        "Captain Mira Holt": {
            "misheard_as": [
                ("Mirror Holt", "Captain Mira Holt"),
                ("Mir", "Mira"),
                ("Myra", "Captain Mira Holt"),
            ],
            "fields": {"Tagline": "A ship's captain", "Player": "Alice"},
        },
        "Bare Term": {"misheard_as": [], "fields": {}},
    }


@pytest.mark.parametrize(
    "text,message",
    [
        ("### A\n### A\n", "duplicate term 'A'"),
        ("- Tagline: x\n", "outside any term"),
        ("### A\n- no colon here\n", "malformed bullet"),
        ("### A\n- Misheard as: x ->\n", "malformed variant"),
        ("### A\nstray text\n", "malformed line"),
    ],
)
def test_parse_vocabulary_errors(tmp_path, text, message):
    path = tmp_path / "bad.md"
    path.write_text(text)
    with pytest.raises(VocabularyParseError, match=message):
        parse_vocabulary(path)
