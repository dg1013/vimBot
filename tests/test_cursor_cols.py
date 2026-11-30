"""Where a cursor may be: the one rule.

A cursor column counts bytes, as vim's cursor() does. The tools that take a
cursor from a person counted characters. A line holding two three-byte
characters and a letter is seven columns wide for vim and three characters
long, so column 7, the letter, was refused as outside the line.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import cursor_cols              # noqa: E402
from executor import run_vim    # noqa: E402

WIDE = "日本q"                  # 3 + 3 + 1 bytes


def test_the_last_column_is_the_last_byte_not_the_last_character():
    assert cursor_cols.problem([WIDE], [1, 7]) is None            # the letter
    assert cursor_cols.problem([WIDE], [1, 4]) is None            # the second character starts here
    assert cursor_cols.problem([WIDE], [1, 8]) is None            # one past the end, as before
    assert cursor_cols.problem([WIDE], [1, 9]) == "cursor col 9 outside line 1 (7 bytes)"
    assert cursor_cols.problem([WIDE], [2, 1]) == "cursor line 2 outside the 1-line buffer"
    assert cursor_cols.problem([""], [1, 1]) is None and cursor_cols.problem([""], [1, 2]) is not None


def test_a_column_inside_a_character_is_refused_because_vim_moves_it():
    """Column 3 counted in characters is the letter. For vim it is the last byte of the
    first character, and vim puts the cursor at that character's start."""
    why = cursor_cols.problem([WIDE], [1, 3])
    assert "inside a character" in why and "starts at byte 1" in why
    assert "starts at byte 4" in cursor_cols.problem([WIDE], [1, 5])
    assert run_vim(WIDE + "\n", "x", mode="keys", cursor=(1, 3))["buffer_after"] == "本q\n"
    assert run_vim(WIDE + "\n", "x", mode="keys", cursor=(1, 7))["buffer_after"] == "日本\n"


def test_the_character_a_column_falls_on():
    assert [cursor_cols.char_index(WIDE, c) for c in range(1, 10)] == [0, 0, 0, 1, 1, 1, 2, 3, 3]
    assert cursor_cols.char_index("", 1) == 0 and cursor_cols.char_index("ab", 0) == 0
    assert cursor_cols.width(WIDE) == 7 and cursor_cols.width("a😀b") == 6
