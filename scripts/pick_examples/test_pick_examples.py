"""Tests for the pick with and without examples (CPU, synthetic rows): `pytest scripts/pick_examples`."""
import math
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pick_examples as PE        # noqa: E402

F = PE.F


def row(samples, scores, labels, direct=0, rid="r1"):
    """A row in fewer.py's shape: per sample its (mode, command) or None, and a result key for those that ran."""
    return {"id": rid, "direct": direct, "dialogue": True, "real": direct,
            "samples": samples, "results": [None if s is None else "buf-" + s[1] for s in samples],
            "score": scores, "label": labels}


def test_the_pick_is_the_top_score():
    r = row([("ex", "a"), ("ex", "b"), None], {("ex", "a"): 1.0, ("ex", "b"): 2.0}, {("ex", "a"): 0, ("ex", "b"): 1})
    seen = F.view(r, range(3))
    assert seen[2] == ("ex", "b")
    assert PE.pick_only(r, seen) == (1, 0)


def test_a_tie_goes_to_the_more_frequent_sample():
    r = row([("ex", "a"), ("ex", "b"), ("ex", "b")], {("ex", "a"): 1.0, ("ex", "b"): 1.0},
            {("ex", "a"): 1, ("ex", "b"): 0})
    assert F.view(r, range(3))[2] == ("ex", "b")


def test_no_parsed_sample_takes_the_single_answer_and_never_asks():
    r = row([None, None, None], {}, {}, direct=1)
    seen = F.view(r, range(3))
    assert seen == (0, -math.inf, None)
    assert PE.pick_only(r, seen) == (1, 0)


def test_coverage_counts_any_right_parsed_sample():
    r = row([("ex", "a"), None, ("keys", "x")], {("ex", "a"): 0.0, ("keys", "x"): -3.0},
            {("ex", "a"): 0, ("keys", "x"): 1})
    assert PE.any_right(r, [0, 1]) == 0
    assert PE.any_right(r, [1, 2]) == 1


def test_the_pick_mean_is_the_mean_over_the_reports_draws():
    cands = [("ex", "c%d" % n) for n in range(16)]
    scores = {c: float(n % 5) for n, c in enumerate(cands)}
    labels = {c: int(n % 3 == 0) for n, c in enumerate(cands)}
    rows = {"r1": row(cands, scores, labels, rid="r1")}
    many = {"r1": [F.view(rows["r1"], s) for s in F.draw_sets(rows["r1"])]}
    first = {"r1": F.view(rows["r1"], range(F.K))}
    arm = F.Arm(rows, many, first, PE.pick_only)
    by_hand = statistics.fmean(labels[max((cands[n] for n in s), key=lambda c: (scores[c], 1, c))]
                               for s in F.draw_sets(rows["r1"]))
    assert len(many["r1"]) == F.DRAWS
    assert arm.value["r1"] == by_hand
    assert arm.rate["r1"] == 0
