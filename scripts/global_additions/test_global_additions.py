"""Tests for the proposed global prompts: `pytest scripts/global_additions`."""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare as C            # noqa: E402
import validate as V           # noqa: E402


def test_case_blind_marks_every_global_pattern_and_nothing_else():
    assert V.case_blind("g/x/d") == "g/\\cx/d"
    assert V.case_blind("2,$v/a/d") == "2,$v/\\ca/d"
    assert V.case_blind("%s/^x.*\\n//|g/^y/.,/^z/d") == "%s/^x.*\\n//|g/\\c^y/.,/^z/d"
    assert V.case_blind("/^\\[db\\]$/,$g/^#/d") == "/^\\[db\\]$/,$g/\\c^#/d"


def row(cmd, buf="a\nB\nc\n", ins="Edit the lines.", **kw):
    r = {"cand": 1, "instruction": ins, "buffer_before": buf, "gold_command": cmd, "mode": "ex",
         "cursor": [1, 1], "tier": "T3", "category": "global", "skill": "move", "domain": "csv", "why": "w"}
    r.update(kw)
    return r


def test_gate_rejects_no_ops_invalid_and_case_dependent_rows():
    assert V.gate(row("g/zzz/d"), set(), set(), set()) == "no-op"
    assert V.gate(row("g/a/qqqq"), set(), set(), set()).startswith("vim rejected it")
    # 'b' matches only the lowercase... the buffer has 'B': case decides the result
    assert V.gate(row("g/b/d", buf="b\nB\nc\n"), set(), set(), set()) == "case decides the result"
    ok = row("g/c/d")
    assert V.gate(ok, set(), set(), set()) is None and ok["buffer_after"] == "a\nB\n"


def test_gate_refuses_a_leakage_key_shared_with_held_out_rows():
    from build_splits import leakage_keys
    r = row("g/c/d")
    held = {k for k in leakage_keys(dict(r, id="x")) if k[0] == "command"}
    assert V.gate(r, held, set(), set()).startswith("leakage key shared with val/test")


def test_gate_refuses_a_train_buffer_and_a_train_pair():
    r = row("g/c/d")
    buf = V.norm(r["buffer_before"])
    assert V.gate(r, set(), {buf}, set()) == "buffer already in train"
    assert V.gate(r, set(), set(), {(r["instruction"], buf)}) == "duplicate of a train row"


def test_selection_is_seeded_and_holds_the_skill_cap():
    cap = V.SKILL_CAPS["sub-on-nonmatch"]
    rows = [row("g/c%d/d" % i, ins="line %d" % i, cand=i, domain="d%d" % i, skill="sub-on-nonmatch")
            for i in range(cap + 20)]
    a = V.select(rows, len(rows), 1)
    assert len(a) == cap and a == V.select(rows, len(rows), 1) and a != V.select(rows, len(rows), 2)


def test_select_caps_commands_and_sentences():
    rows = [row("g/c/d", ins="same", cand=i, domain="d%d" % i) for i in range(6)]
    assert len(V.select(rows, 10, 1)) == V.PER_COMMAND
    rows = [row("g/c%d/d" % i, ins="same words", cand=i, domain="d%d" % i) for i in range(6)]
    assert len(V.select(rows, 10, 1)) == V.PER_SENTENCE


def test_compare_paired_counts_and_mcnemar():
    r = C.paired({"a": 0, "b": 1, "c": 1}, {"a": 1, "b": 1, "c": 0}, ["a", "b", "c", "zz"])
    assert (r["n"], r["gained"], r["lost"]) == (3, 1, 1) and r["p"] == 1.0
    assert abs(C.mcnemar_p(6, 0) - 0.03125) < 1e-12
