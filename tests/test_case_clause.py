"""Tests for scripts/case_clause.py — the varied case clause (paraphrase diversity).

Pins what the 2026-09-04 wording pass learned the hard way: the clause must
read as English in the sentence it lands in, must never strand a trailing
modifier, and must always say something the case classifier recognises.
"""

import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from case_profile import _SAYS_CASE, _case_is_shown       # noqa: E402
from case_clause import add_case_clause, shape, variants  # noqa: E402

SENTENCES = [
    "Delete lines that contain words starting with 'qu'.",
    "Keep only lines which contain the letter 'w' twice.",
    "Delete lines using 'ink' or 'owl'",
    "Delete lines that ends with 'XYZ' and contain two numbers.",
    "Keep only lines containing 'QRS', but not 'MNO'",
    "Keep only lines starting with a 'W'.",
    "Keep only lines containing words that end with 'K'",
    "Delete lines with the word 'Harbor' in them.",
    "Keep only lines that begin with 'And' or 'But'.",
    "Delete lines that contain 'Maple' but do not contain 'Mango'.",
    "Keep only lines that contain 'Ada Lovelace' and contain 'NASA'.",
    "Delete lines where the letter q appears more than one time",
]


def explicit(text):
    return bool(_SAYS_CASE.search(text)) or _case_is_shown(text)


@pytest.mark.parametrize("ins", SENTENCES)
def test_every_variant_states_the_case(ins):
    opts = variants(ins)
    assert opts, ins
    for v in opts:
        assert explicit(v), (ins, v)


@pytest.mark.parametrize("ins", SENTENCES)
def test_no_variant_is_a_no_op(ins):
    assert all(v != ins for v in variants(ins))


@pytest.mark.parametrize("ins", SENTENCES)
def test_chosen_clause_is_stable_and_explicit(ins):
    first = add_case_clause(ins, "row-1")
    assert first == add_case_clause(ins, "row-1")     # same row, same wording
    assert explicit(first)


def test_the_same_sentence_varies_across_rows():
    ins = "Delete lines that contain words starting with 'qu'."
    got = {add_case_clause(ins, "kb13-%04d" % n) for n in range(60)}
    assert len(got) >= 4, got


def test_singular_in_capital_is_never_produced():
    # "the letter 'G' in capital" is not English; the trailing form has to be
    # plural, and the adjective form goes in front of the noun.
    for ins in SENTENCES:
        for v in variants(ins):
            assert not re.search(r"\bin capital\b(?!s)", v), v


def test_capital_letters_are_named_without_repeats():
    # 'Maple' and 'Mango' share an M: "a capital M and a capital M" is wrong.
    ins = "Delete lines that contain 'Maple' but do not contain 'Mango'."
    for v in variants(ins):
        assert "a capital M and a capital M" not in v, v


def test_a_trailing_clause_is_only_used_when_the_literal_ends_the_clause():
    # "the letter 'w' in lowercase twice" strands "twice" -- that shape must
    # not appear; the fix is an attributive form or a closing sentence.
    ins = "Keep only lines which contain the letter 'w' twice."
    for v in variants(ins):
        assert "'w' in lowercase twice" not in v, v


def test_shape_detection():
    assert shape("words starting with 'qu'") == "lower"
    assert shape("ends with 'XYZ'") == "upper"
    assert shape("starting with a 'W'") == "capletter"
    assert shape("the word 'Harbor'") == "initial"
    assert shape("'Ada Lovelace' and 'NASA'") == "mixed"
    assert shape("the letter q appears twice") == "none"
