"""Tests for the side-by-side comparison (CPU only): `pytest scripts/comparison`."""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_test_v2 as C        # noqa: E402


def test_wilson_interval_is_inside_0_100_and_contains_the_rate():
    lo, hi = C.wilson(233, 429)
    assert 0 <= lo < 100 * 233 / 429 < hi <= 100
    assert round(lo, 1) == 49.6 and round(hi, 1) == 59.0
    lo0, hi0 = C.wilson(0, 10)
    assert lo0 == 0 or abs(lo0) < 1e-9 and hi0 > 0


def test_paired_counts_and_exact_mcnemar():
    ids = list(range(10))
    ref = {i: int(i < 5) for i in ids}
    row = {i: int(i < 3 or i in (7, 8, 9)) for i in ids}
    g, l, p = C.paired(ref, row, ids)
    assert (g, l) == (3, 2)
    assert C.mcnemar_p(0, 0) == 1.0 and C.mcnemar_p(37, 13) < 0.002 and C.mcnemar_p(5, 5) == 1.0


def test_unions_count_each_row_once():
    ids = list(range(6))
    rows = {"verifier-4b": {"outcome": {i: int(i in (0, 1, 2)) for i in ids}},
            "sample-rule": {"outcome": {i: int(i in (2, 3)) for i in ids}}}
    old = C.UNION_PAIRS
    try:
        C.UNION_PAIRS = [("verifier-4b", "sample-rule")]
        u = C.unions(rows, ids)[0]
    finally:
        C.UNION_PAIRS = old
    assert (u["both"], u["only_a"], u["only_b"]) == (1, 2, 1) and u["either_pct"] == round(100 * 4 / 6, 1)


def test_buffer_key_ignores_one_trailing_newline_only():
    assert C.key("a\nb\n") == C.key("a\nb") == ("a", "b")
    assert C.key("a\nb\n\n") != C.key("a\nb")


def test_every_reference_figure_is_pinned():
    assert C.RECORDED["served"] == 233 and C.RECORDED["sample-rule"] == 256


def test_a_rows_tokens_come_from_its_own_run_or_stay_blank(tmp_path):
    import json
    run = tmp_path / "run"
    run.mkdir()
    (run / "completions_test.jsonl").write_text("".join(
        json.dumps({"id": i, "output_tokens": n, "prompt_tokens": 120}) + "\n" for i, n in (("a", 20), ("b", 26))))
    assert C.row_tokens(run, ["a", "b"]) == (23.0, 120.0)
    assert C.row_tokens(tmp_path / "exec-log-only", ["a", "b"]) == (None, None)


def test_a_question_is_counted_once_in_every_asking_policy():
    """`real.tokens` already holds the question's tokens. The comparison added
    `question_tokens` again, so a policy that always asks read 57.5 generated tokens per
    request where it spent 36.8, and every policy that asks some of the time was inflated
    on the rows it asked."""
    verdicts = {"a": {"question_tokens": 20, "real": {"tokens": 36}},     # 16 for the answer + 20
                "b": {"question_tokens": 10, "real": {"tokens": 25}},
                "c": {"question_tokens": 12, "real": {"tokens": None}}}  # no answer after the reply
    dialogue = {i: C.dialogue_tokens(v) for i, v in verdicts.items()}
    assert dialogue == {"a": 36, "b": 25, "c": 0}
    ids = ["a", "b", "c"]
    assert C.asking_tokens(0.0, dialogue, lambda i: True, ids) == (36 + 25 + 0) / 3          # always ask
    asks = {"a": True, "b": False, "c": False}
    assert C.asking_tokens(12.0, dialogue, asks.get, ids) == 12.0 + 36 / 3                  # ask where unsure
    assert C.asking_tokens(12.0, dialogue, lambda i: False, ids) == 12.0
    src = (HERE / "compare_test_v2.py").read_text(encoding="utf-8")
    assert src.count("asking_tokens(") == 5 and '["question_tokens"]' not in src


def test_the_scorer_still_counts_the_question_inside_real_tokens():
    """The comparison relies on this: if the scorer stops adding the question, it has to
    add it back."""
    score = (HERE.parent / "clarify" / "score.py").read_text(encoding="utf-8")
    assert '"tokens": a["output_tokens"] + (q_tokens if cond in ("placebo", "real") else 0),' in score
