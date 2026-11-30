"""Where a cursor may be, and which character it is on. One rule for every tool.

A cursor is [line, column], both counted from 1, and the column counts bytes:
it is handed to vim's cursor() as it stands. The tools that take a cursor from
a person used to count characters. So they refused column 7 of a line
holding two three-byte characters and an "x", where vim puts the cursor on
the "x".
"""


def width(line):
    """The length of a line as vim counts it: its bytes in UTF-8."""
    return len(line.encode("utf-8"))


def char_index(line, col):
    """The index in `line` of the character that byte column `col` falls on.
    len(line) when the column is past the end."""
    return len(line.encode("utf-8")[:max(0, col - 1)].decode("utf-8", "ignore"))


def problem(lines, cur):
    """Why `cur` is not a place in the buffer `lines`, or None when it is one.

    One past the last byte is allowed, as it always was: vim puts that cursor
    on the last character. A column inside a character is refused. vim moves
    it back to the character's first byte, so it is never the place that was
    meant, and it is what a column counted in characters turns into.
    """
    line, col = cur
    if not 1 <= line <= len(lines):
        return "cursor line %d outside the %d-line buffer" % (line, len(lines))
    text = lines[line - 1]
    wide = width(text)
    if not 1 <= col <= max(1, wide + 1):
        return "cursor col %d outside line %d (%d bytes)" % (col, line, wide)
    if col <= wide:
        first = width(text[:char_index(text, col)]) + 1
        if first != col:
            return ("cursor col %d is inside a character of line %d (it starts at byte %d): "
                    "columns count bytes" % (col, line, first))
    return None

