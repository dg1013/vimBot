"""The hand-authored case gate: what it takes from a draft on trust is nothing.

Three things it used to take on trust. A cursor column counted in characters
(so a valid byte column was refused). A stated result made of blanks, which
counted as no statement, so vim's own answer went in as the gold result. And
the parent of a rewording inside one batch, written out as a stand-in that
names no row.
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import ingest_handcrafted as ing    # noqa: E402


def _draft(**over):
    d = {"instruction": "Erase the glyph at the caret", "mode": "keys", "command": "x",
         "buffer_before": "日本q\n", "cursor": [1, 7], "category": "operator-motion"}
    d.update(over)
    return d


def _gate(d, **kw):
    return ing.gate(d, 0, set(), {}, **kw)


# ------------------------------------------------------------------ byte columns

def test_the_gate_takes_the_column_vim_takes():
    row, why = _gate(_draft())                       # column 7 is the letter: three characters, seven bytes
    assert why is None and row["buffer_after"] == "日本\n" and row["cursor"] == [1, 7]


def test_the_gate_refuses_a_column_vim_would_move():
    row, why = _gate(_draft(cursor=[1, 3]))          # the letter, counted in characters
    assert row is None and "inside a character" in why and "columns count bytes" in why
    row, why = _gate(_draft(cursor=[1, 9]))
    assert row is None and why == "cursor col 9 outside line 1 (7 bytes)"
    row, why = _gate(_draft(cursor=[2, 1]))
    assert row is None and why == "cursor line 2 outside the 1-line buffer"


# ------------------------------------------------------------------ a stated result

def _stated(expected, command="s/a //", buffer="a b\n"):
    d = _draft(instruction="Strip the opening token plus its trailing gap", mode="ex", command=command,
               buffer_before=buffer, cursor=[1, 1], category="substitute")
    if expected is not ...:
        d["expected_after"] = expected
    return _gate(d)


def test_a_blank_stated_result_is_a_statement():
    """Three spaces were stated and the command left "b". The row was taken, with "b" as gold."""
    for blank in ("   ", "", "\n", " \n \n"):
        row, why = _stated(blank)
        assert row is None and why.startswith("vim disagrees."), repr(blank)
    row, why = _stated("b")
    assert why is None and row["buffer_after"] == "b\n"


def test_only_a_missing_result_states_nothing():
    for absent in (..., None):
        row, why = _stated(absent)
        assert why is None and row["buffer_after"] == "b\n"
    row, why = _stated(5)
    assert row is None and why == "expected_after must be text, got int"


def test_a_result_that_really_is_blank_can_be_stated():
    row, why = _stated("   ", command="s/.*/   /")
    assert why is None and row["buffer_after"] == "   \n"
    row, why = _stated("", command="%d")             # the emptied buffer
    assert why is None and row["buffer_after"] == ""
    row, why = _stated("\n", command="%d")           # one empty line is not the empty buffer
    assert row is None and why.startswith("vim disagrees.")


# ------------------------------------------------------------------ a rewording inside one batch

def _batch(*drafts, allow=True):
    pairs, triples, out = set(), {}, []
    for i, d in enumerate(drafts):
        out.append(ing.gate(d, i, pairs, triples, allow))
    return out


def test_a_rewording_in_the_same_batch_names_its_parent_by_id():
    first = _draft()
    broken = _draft(instruction="Remove the letter x", cursor=[1, 3])            # refused: draft 1 gets no id
    second = _draft(instruction="Take the last letter off this line")
    (r0, _), (r1, why1), (r2, _) = _batch(first, broken, second)
    assert r1 is None and why1
    assert r2["paraphrase_of"] == "batch[0]"                                      # all the gate can know
    rows = ing.assign_ids([(0, r0), (2, r2)], 900041)
    assert [r["id"] for r in rows] == ["hc-900042", "hc-900043"]
    assert "paraphrase_of" not in r0 and r2["paraphrase_of"] == "hc-900042"


def test_a_repeat_without_the_flag_is_refused_and_says_which_draft():
    (_, _), (row, why) = _batch(_draft(), _draft(instruction="Take the last letter off this line"), allow=False)
    assert row is None and "of draft[0] of this batch" in why and "--allow-paraphrase" in why


def test_the_written_rows_hold_no_stand_in(tmp_path, monkeypatch, capsys):
    out = tmp_path / "data" / "v4" / "handcrafted_cases.jsonl"
    out.parent.mkdir(parents=True)
    out.write_text(json.dumps({"id": "hc-900000", "instruction": "An earlier row", "buffer_before": "zz\n",
                               "gold_command": "x", "cursor": [1, 1]}) + "\n", encoding="utf-8")
    drafts = tmp_path / "drafts.json"
    drafts.write_text(json.dumps([_draft(), _draft(instruction="Take the last letter off this line")]),
                      encoding="utf-8")
    monkeypatch.setattr(ing, "REPO", tmp_path)
    monkeypatch.setattr(ing, "DATASETS", {"v4": ["handcrafted_cases.jsonl"]})
    monkeypatch.setattr(sys, "argv", ["ingest_handcrafted.py", "--input", str(drafts), "--allow-paraphrase"])
    assert ing.main() == 0
    text = out.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines()]
    assert [r["id"] for r in rows] == ["hc-900000", "hc-900001", "hc-900002"]      # numbered on from what is there
    assert rows[2]["paraphrase_of"] == "hc-900001" and "batch[" not in text
    # the next batch starts from what is on disk, and its rewording names a row that exists
    drafts.write_text(json.dumps([_draft(instruction="Cut the final letter from the line")]), encoding="utf-8")
    assert ing.main() == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert rows[3]["id"] == "hc-900003" and rows[3]["paraphrase_of"] == "hc-900001"
