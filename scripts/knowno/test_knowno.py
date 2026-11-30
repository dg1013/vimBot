"""KnowNo on vimBot: the sets, the systems, the prompts and the report, on made-up rows (no GPU, no data).

    python -m pytest scripts/knowno
"""
import inspect
import json
import math
import pathlib
import random
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import knowno_lib as L                                            # noqa: E402
import mcqa                                                       # noqa: E402
import menus                                                      # noqa: E402
import open_question                                              # noqa: E402
import picker                                                     # noqa: E402
import report                                                     # noqa: E402

NONE = L.NONE
POST_HOC_BOOT = open_question.N_BOOT                              # as shipped, before the fixture below lowers it


@pytest.fixture(autouse=True)
def few_resamples_for_the_post_hoc_section(monkeypatch):
    """Every report built here also builds the post-hoc section. On made-up rows 200 resamples per interval run
    the same code as the 10,000 a real report takes."""
    monkeypatch.setattr(open_question, "N_BOOT", 200)


def opt(key, right=0, v=0.0, n=1, rep=("ex", "d")):
    return {"key": key, "n": n, "rep": list(rep), "right": right, "v": v, "members": [[rep[0], rep[1], n]]}


def served_row(samples, results, label, score):
    return {"id": "r1", "samples": samples, "results": results, "label": label, "score": score}


# ------------------------------------------------------------ options

def test_classes_group_by_result_and_skip_failed_samples():
    a, b, c = ("ex", "1d"), ("ex", "d"), ("keys", "dd")
    row = served_row([list(a), list(b), None, list(c), list(b), list(a), list(a), list(c)],
                     ["X", "X", None, "Y", "X", "X", "X", None],
                     {a: 1, b: 1, c: 0}, {a: 0.5, b: 2.0, c: -1.0})
    got = L.classes_by_result(row, 8)
    assert [o["key"] for o in got] == ["X", "Y"]                  # first-seen order; the failed dd is in no class
    x, y = got
    assert (x["n"], x["rep"], x["right"], x["v"]) == (5, ["ex", "1d"], 1, 2.0)   # most sampled; the largest logit
    assert (y["n"], y["rep"], y["right"]) == (1, ["keys", "dd"], 0)
    assert L.truth_keys(got) == ["X"]


def test_the_shown_command_is_the_earliest_on_a_tie():
    a, b = ("ex", "1d"), ("ex", "d")
    row = served_row([list(b), list(a)], ["X", "X"], {a: 0, b: 0}, {a: 0.0, b: 0.0})
    assert L.classes_by_result(row, 2)[0]["rep"] == ["ex", "d"]


def test_one_result_cannot_carry_two_verdicts():
    a, b = ("ex", "1d"), ("ex", "d")
    row = served_row([list(a), list(b)], ["X", "X"], {a: 1, b: 0}, {a: 0.0, b: 0.0})
    with pytest.raises(ValueError):
        L.classes_by_result(row, 2)


def test_options_by_text_keep_failing_commands_and_several_right_ones():
    a, b, c = ("ex", "1d"), ("ex", "d"), ("keys", "dd")
    row = served_row([list(a), list(b), list(c), None], ["X", "X", None, None], {a: 1, b: 1, c: 0},
                     {a: 0.5, b: 2.0, c: -1.0})
    got = L.options_by_text(row, 4)
    assert [o["key"] for o in got] == ["ex: 1d", "ex: d", "keys: dd"]
    assert L.truth_keys(got) == ["ex: 1d", "ex: d"]
    p = L.probs_v(got)
    assert L.truth_score(p, got) == p["ex: d"]                    # the right option the score likes best


# ------------------------------------------------------------ scores

def test_verifier_probabilities_are_the_odds_with_none_at_one():
    p = L.probs_from_logits({"a": 1.0, "b": -2.0})
    z = 1 + math.exp(1.0) + math.exp(-2.0)
    assert p["a"] == pytest.approx(math.exp(1.0) / z)
    assert p[NONE] == pytest.approx(1 / z)
    assert sum(p.values()) == pytest.approx(1.0)
    assert L.probs_from_logits({}) == {NONE: 1.0}
    big = L.probs_from_logits({"a": 800.0, "b": -800.0})          # no overflow
    assert big["a"] == pytest.approx(1.0) and sum(big.values()) == pytest.approx(1.0)


def test_frequency_probabilities_give_failed_samples_to_none():
    p = L.probs_f([opt("a", n=5), opt("b", n=1)], 8)
    assert p == {"a": 5 / 9, "b": 1 / 9, NONE: 3 / 9}
    assert L.probs_f([], 8) == {NONE: 1.0}


def test_letter_probabilities_must_be_this_rows_options():
    opts = [opt("a"), opt("b")]
    assert L.probs_m(opts, {"id": "r", "p": {"a": 0.5, "b": 0.2, NONE: 0.3}})[NONE] == 0.3
    assert L.probs_m([], None) == {NONE: 1.0}
    with pytest.raises(ValueError):
        L.probs_m(opts, {"id": "r", "p": {"a": 0.7, NONE: 0.3}})


# ------------------------------------------------------------ conformal sets

def test_qhat_is_the_conformal_quantile():
    scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]        # 1 - s = 0.1 .. 0.9
    assert L.qhat(scores, 0.2) == pytest.approx(0.8)              # ceil(10 * 0.8) = 8th smallest
    assert L.qhat(scores, 0.5) == pytest.approx(0.5)
    assert L.qhat(scores, 0.05) == 1.0                            # ceil(9.5) = 10 > 9: the level cannot be reached


def test_sets_are_never_empty_hold_the_top_label_and_grow_with_q():
    p = {"a": 0.5, "b": 0.3, NONE: 0.2}
    assert L.pred_set(p, 0.0) == {"a"}
    assert L.pred_set(p, 0.5) == {"a"}
    assert L.pred_set(p, 0.7) == {"a", "b"}
    assert L.pred_set(p, 1.0) == {"a", "b", NONE}
    last = set()
    for q in [i / 20 for i in range(21)]:
        cur = L.pred_set(p, q)
        assert last <= cur
        last = cur


def test_a_calibration_row_is_always_covered_at_its_own_quantile():
    rng = random.Random(1)
    for _ in range(200):
        v = {"k%d" % j: rng.uniform(-6, 6) for j in range(rng.randint(1, 5))}
        p = L.probs_from_logits(v)
        y = rng.choice(list(p))
        assert y in L.pred_set(p, 1.0 - p[y])


def test_coverage_meets_the_target_on_exchangeable_rows():
    """The guarantee itself: rows from one distribution, whatever the score's quality."""
    rng = random.Random(7)
    options, probs = {}, {}
    for i in range(600):
        m = rng.randint(0, 4)
        opts = [opt("k%d" % j, v=rng.gauss(0, 2)) for j in range(m)]
        truth = rng.randrange(m + 1)                              # index m is "none of these"
        if truth < m:
            opts[truth]["right"] = 1
            opts[truth]["v"] += 1.0                               # a weakly informative score
        options[i], probs[i] = opts, L.probs_v(opts)
    for eps in (0.3, 0.2, 0.1):
        got = L.resplit_coverage(list(options), options, probs, eps, 300, splits=300)
        assert got["mean"] >= 100 * (1 - eps) - 0.5


def test_decide_and_outcome():
    opts = [opt("a", right=1), opt("b")]
    assert L.decide({"a": 0.1, "b": 0.1, NONE: 0.8}, 0.3)[:2] == ("abstain", [])
    assert L.decide({"a": 0.8, "b": 0.1, NONE: 0.1}, 0.3)[:2] == ("answer", ["a"])
    assert L.decide({"a": 0.5, "b": 0.4, NONE: 0.1}, 0.6)[:2] == ("ask", ["a", "b"])
    assert L.decide({"a": 0.5, "b": 0.1, NONE: 0.4}, 0.6)[:2] == ("ask", ["a"])        # one option and "none": it asks

    assert L.outcome("abstain", [], opts) == {"perfect": 0, "picked": 0, "wrong_perfect": 0, "wrong_picked": 0}
    assert L.outcome("answer", ["a"], opts)["perfect"] == 1
    assert L.outcome("answer", ["b"], opts) == {"perfect": 0, "picked": 0, "wrong_perfect": 1, "wrong_picked": 1}
    assert L.outcome("ask", ["a", "b"], opts)["picked"] is None                         # never put to the picker
    assert L.outcome("ask", ["a", "b"], opts, "a") == {"perfect": 1, "picked": 1, "wrong_perfect": 0, "wrong_picked": 0}
    assert L.outcome("ask", ["a", "b"], opts, "b") == {"perfect": 1, "picked": 0, "wrong_perfect": 0, "wrong_picked": 1}
    assert L.outcome("ask", ["a", "b"], opts, NONE) == {"perfect": 1, "picked": 0, "wrong_perfect": 0, "wrong_picked": 0}
    assert L.outcome("ask", ["a", "b"], opts, "")["wrong_picked"] == 0                  # no letter: no command
    assert L.outcome("ask", ["b"], opts, "b") == {"perfect": 0, "picked": 0, "wrong_perfect": 0, "wrong_picked": 1}


def test_covered_counts_none_as_a_label_and_any_right_option():
    opts = [opt("a", right=1), opt("b", right=1), opt("c")]
    assert L.covered({"b"}, opts) and not L.covered({"c", NONE}, opts)
    assert L.covered({NONE}, [opt("c")]) and not L.covered({"c"}, [opt("c")])
    assert L.covered({NONE}, [])


def test_answer_anyway_changes_only_the_no_command_rows():
    options = {1: [opt("a", right=1, v=-3.0)], 2: [opt("a", v=-3.0)], 3: [], 4: [opt("a", right=1, v=5.0)]}
    probs = {i: L.probs_v(o) for i, o in options.items()}
    _, rows = L.run_system([4], [1, 2, 3, 4], options, probs, 0.5)
    assert [rows[i]["action"] for i in (1, 2, 3, 4)] == ["abstain", "abstain", "abstain", "answer"]
    assert rows[1]["perfect"] == 0 and rows[1]["anyway"]["perfect"] == 1               # withheld a right command
    assert rows[2]["wrong_perfect"] == 0 and rows[2]["anyway"]["wrong_perfect"] == 1   # withheld a wrong one
    assert rows[3]["anyway"] == {"perfect": 0, "picked": 0, "wrong_perfect": 0, "wrong_picked": 0}   # no option to give
    assert rows[4]["anyway"]["perfect"] == rows[4]["perfect"] == 1
    s = L.summarize(rows)
    assert (s["abstains"], s["right_perfect"], s["anyway"]["right_perfect"], s["anyway"]["wrong_perfect"]) == (75.0, 25.0, 50.0, 25.0)


def test_matched_level_is_the_closest_question_rate_on_the_calibration_rows():
    rng = random.Random(3)
    options, probs = {}, {}
    for i in range(300):
        opts = [opt("k%d" % j, v=rng.gauss(0, 2), right=0) for j in range(rng.randint(1, 4))]
        if rng.random() < 0.6:
            rng.choice(opts)["right"] = 1
        options[i], probs[i] = opts, L.probs_v(opts)
    ids = list(options)
    level = L.matched_eps(ids, options, probs, 0.40)

    def rate(lv):
        _, rows = L.run_system(ids, ids, options, probs, round(1 - lv, 2))
        return sum(r["action"] == "ask" for r in rows.values()) / len(rows)
    assert all(abs(rate(level) - 0.40) <= abs(rate(lv) - 0.40) + 1e-12 for lv in L.GRID)


def test_menu_key_ignores_order_and_the_shown_order_is_seeded():
    assert L.menu_key(["b", "a"]) == L.menu_key(["a", "b"]) == "a|b"
    keys = ["k%d" % j for j in range(6)]
    one = L.shown_order("row", keys)
    assert sorted(one) == sorted(keys) and one == L.shown_order("row", list(reversed(keys)))
    assert any(L.shown_order("row%d" % n, keys) != one for n in range(5))


def test_statistics():
    assert L.mcnemar_p(0, 0) == 1.0 and L.mcnemar_p(10, 0) == pytest.approx(2 / 2 ** 10)
    a = {i: 0 for i in range(100)}
    b = {i: int(i < 30) for i in range(100)}
    c = L.compare(a, b, list(a))
    assert (c["gained"], c["lost"], c["diff_pts"], c["verdict"]) == (30, 0, 30.0, "helps")
    assert L.compare(b, a, list(a))["verdict"] == "hurts" and L.compare(a, a, list(a))["verdict"] == "tied"
    lo, hi = L.wilson(50, 100)
    assert lo < 50 < hi and L.wilson(0, 0) is None


# ------------------------------------------------------------ the picker

def test_pick_is_read_from_the_reply_only():
    keys = ["x", "y"]
    assert picker.parse_pick("Check: A does it.\nPick: B", keys) == ("y", "B")
    assert picker.parse_pick("Check: ok\nPick: a) ex: d", keys) == ("x", "A")
    assert picker.parse_pick("Check: neither\nPick: C", keys) == (NONE, "C")            # the last letter
    assert picker.parse_pick("Check: neither\nPick: none of these", keys) == (NONE, "C")
    assert picker.parse_pick('Check: neither\nPick: "None of these"', keys) == (NONE, "C")
    assert picker.parse_pick("Check: hm\nPick: D", keys) == ("", "D")                   # no such letter on this menu
    assert picker.parse_pick("I would pick A.", keys) == ("", "")                       # no pick line
    assert picker.parse_pick("Pick: A\n</think>\n\nCheck: no\nPick: B", keys) == ("y", "B")   # reasoning is not the reply
    assert picker.parse_pick("Check: x\nPick: Apply the first", keys) == ("", "")       # a word, not a letter
    assert picker.parse_pick("Check: x\nPick: a candidate that works", keys) == ("", "")
    assert picker.parse_pick("Check: x\nPick: B because A fails", keys) == ("y", "B")
    assert picker.parse_pick("Check: x\nPick: **B**", keys) == ("y", "B")
    assert picker.parse_pick("Check: x\nPick: (A)", keys) == ("x", "A")
    assert picker.parse_pick("Check: x\nPick: b.", keys) == ("y", "B")


def test_pick_on_the_same_line_as_the_check_is_read_and_the_last_pick_decides():
    """Addendum 2: 2 of the first 576 replies wrote "Check: ... Pick: B" on one line, and a reader anchored to the
    start of a line took them for no pick."""
    keys = ["x", "y"]
    assert picker.parse_pick("Check: only the second one does it. Pick: B", keys) == ("y", "B")
    assert picker.parse_pick("Check: only the second one does it. Pick: B", ["x"]) == (NONE, "B")   # one option: B is none
    assert picker.parse_pick("Check: my first pick: A was wrong.\nPick: B", keys) == ("y", "B")
    assert picker.parse_pick is L.parse_pick


def test_stored_picks_are_read_again_from_the_reply(tmp_path):
    L.write_jsonl(tmp_path / "picks.jsonl", [
        {"id": "r1", "menu_key": "x|y", "shown": ["y", "x"], "pick": "", "raw": "Check: fine. Pick: A"},
        {"id": "r2", "menu_key": "x", "shown": ["x"], "pick": "x", "raw": "Check: no.\nPick: B"},
        {"id": "r3", "menu_key": "x", "pick": "x"}])                  # no reply stored: the pick as written
    assert L.load_picks(tmp_path) == {("r1", "x|y"): "y", ("r2", "x"): NONE, ("r3", "x"): "x"}


def test_menu_lines_end_with_none_of_these():
    lines = picker.menu_lines([["ex", "%s/a/b/"], ["keys", "dd"]])
    assert lines == ["A) ex: %s/a/b/", "B) keys: dd", "C) none of these"]
    case = {"instruction": "do it", "buffer_before": "a\nb", "buffer_after": "b", "cursor": [1, 1]}
    turn = picker.pick_user_turn(case, [["ex", "1d"]])
    assert "A) ex: 1d\nB) none of these" in turn and "gold" not in turn
    assert "Buffer after (the result you want):\n<<<\nb\n>>>" in turn


def test_batches_hold_rows_times_width_within_the_budget():
    n_tokens = [100, 200, 300, 2000, 9000]
    got = picker.batches(list(range(5)), n_tokens, 1024, 8000, batch_max=16)
    assert got == [[0, 1, 2], [3], [4]]                           # a row too long for the budget goes alone
    for b in got[:2]:
        assert len(b) * (max(n_tokens[j] for j in b) + 1024 + picker.REPLY_MAX_TOKENS) <= 8000
    assert picker.batches(list(range(40)), [10] * 40, 0, 10 ** 9, batch_max=16)[0] == list(range(16))


def test_deadline_is_the_next_time_the_clock_reads_it():
    import datetime
    now = datetime.datetime(2026, 11, 14, 0, 30)
    assert picker.deadline_epoch("07:00", now) == datetime.datetime(2026, 11, 14, 7, 0).timestamp()
    assert picker.deadline_epoch("00:10", now) == datetime.datetime(2026, 11, 15, 0, 10).timestamp()


# ------------------------------------------------------------ the letter score

def test_orders_start_with_the_most_sampled_and_are_distinct():
    classes = [opt("a", n=1), opt("b", n=5), opt("c", n=2)]
    got = mcqa.orders_for("row", classes)
    assert got[0] == ["b", "c", "a"] and len(got) == 4 and len({tuple(g) for g in got}) == 4
    assert mcqa.orders_for("row", classes[:1]) == [["a"]]
    assert sorted(map(tuple, mcqa.orders_for("row", classes[:2]))) == [("a", "b"), ("b", "a")]
    five = [opt("k%d" % j, n=1) for j in range(5)]
    got = mcqa.orders_for("row", five)
    assert len(got) == 4 and len({tuple(g) for g in got}) == 4 and got == mcqa.orders_for("row", five)


def test_letter_probabilities_average_over_orders_per_option():
    orders = [["a", "b"], ["b", "a"]]
    logits = [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]                   # "a" gets the large logit in both orders
    p = mcqa.average(orders, logits)
    e = math.exp(2.0)
    assert p["a"] == pytest.approx(e / (e + 2)) and p["b"] == pytest.approx(1 / (e + 2))
    assert p[NONE] == pytest.approx(1 / (e + 2)) and sum(p.values()) == pytest.approx(1.0)


def test_letter_logits_read_each_prompts_last_real_token():
    """A made-up decoder whose hidden state at a position is that token's embedding: the logits must come from each
    sequence's last real token whatever the padding and batching, and logz must be the whole vocabulary's mass."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    vocab_n, hidden = 50, 8
    emb = torch.randn(vocab_n, hidden)
    weight = torch.randn(vocab_n, hidden)

    class Decoder:
        def __call__(self, input_ids, attention_mask, use_cache):
            return type("Out", (), {"last_hidden_state": emb[input_ids]})()

    class Model:
        model = Decoder()
        device = "cpu"

        def eval(self):
            return self

        def get_output_embeddings(self):
            return type("Head", (), {"weight": weight})()

    tok = type("Tok", (), {"pad_token_id": 0, "eos_token_id": 0})()
    letters = [3, 7, 11]
    seqs = [[5, 6, 9], [4], [8, 8, 8, 8, 21], [30, 2]]
    logz = []
    got = mcqa.letter_logits(Model(), tok, seqs, letters, batch_tokens=6, logz=logz)     # forces several batches
    for s, lg, z in zip(seqs, got, logz):
        full = emb[s[-1]] @ weight.T
        assert lg == pytest.approx([float(full[t]) for t in letters], abs=1e-4)
        assert z == pytest.approx(float(torch.logsumexp(full, dim=-1)), abs=1e-4)
        assert 0 < mcqa.letter_mass(lg, z) < 1
    for a, b in zip(mcqa.letter_logits(Model(), tok, seqs, letters), got):                # one batch: the same
        assert a == pytest.approx(b, abs=1e-4)
    assert mcqa.letter_mass([0.0, 0.0], None) is None


def test_mcqa_prompt_is_the_fixed_user_turn_plus_the_list():
    from prompt import render_user
    case = {"instruction": "delete line 1", "buffer_before": "a\nb", "cursor": [1, 1]}
    msgs = mcqa.mcqa_messages(case, [["ex", "1d"], ["keys", "dd"]])
    assert msgs[0]["content"] == mcqa.MCQA_SYSTEM
    assert msgs[1]["content"] == render_user("delete line 1", "a\nb", [1, 1]) + \
        "\nCandidates:\nA) ex: 1d\nB) keys: dd\nC) none of these"


# ------------------------------------------------------------ the report, end to end on made-up rows

def made_up_run(tmp_path, n=120, seed=5):
    rng = random.Random(seed)
    rows, picks = [], []
    for i in range(n):
        m = rng.choice([0, 1, 1, 1, 2, 3])
        opts = [opt("r%d_%d" % (i, j), v=rng.gauss(-0.5, 2), n=rng.randint(1, 4), rep=("ex", "%dd" % (j + 1))) for j in range(m)]
        if opts and rng.random() < 0.65:
            pick = max(opts, key=lambda o: o["v"] + rng.gauss(0, 1.5))
            pick["right"] = 1
        split = "val" if i < n // 2 else "test"
        right = int(bool(opts) and rng.random() < 0.5)
        rows.append({"id": "row%03d" % i, "split": split, "tier": rng.choice(["T1", "T2", "T3"]),
                     "part": "test" if split == "test" else ("choosing" if i % 2 else "untouched"),
                     "base": {"direct": right, "real": right, "placebo": right, "dialogue": True,
                              "rule_one": [right, int(rng.random() < 0.4)], "rule_mean": [right, 0.4],
                              "gate_one": [right, int(rng.random() < 0.2)], "gate_mean": right,
                              "pick_one": right, "top8": 5},
                     "k8": opts, "t8": opts, "k32": opts, "failed8": 0})
    L.write_jsonl(tmp_path / "options.jsonl", rows)
    return rows


def test_report_runs_without_letters_or_picks_and_says_what_is_missing(tmp_path):
    made_up_run(tmp_path)
    rep = report.build(tmp_path)
    assert set(rep["missing_scores"]) == {"M_served", "M_base"} and set(rep["scores"]) == {"V", "F"}
    v = rep["readings"]["V"]["asks~40%"]
    assert "Q" in v["main"] and "Q" in v["anyway"]
    text = report.render(rep)
    assert "Not in this report yet" in text and "G: is coverage consistent with the target?" in text
    for g in rep["scores"]["V"]["guarantee"].values():       # the lower end at the target implies the upper one
        assert g["consistent"] == (g["ci95"][1] >= g["target"]) and (not g["reaches"] or g["consistent"])
    if rep["scores"]["V"]["levels"]["asks~40%"]["asks"] > 0:
        assert "not_picked" in v["main"] and "never put to the picker" in text
    assert report.headline(rep).startswith("report: V matched to 40% questions")


def test_no_command_rows_are_counted_not_what_is_left_of_100():
    """7 rows: 3 right, 1 wrong, 3 with nothing. Rounded, 42.9 + 14.3 leaves 42.8 of 100, but 3 of 7 is 42.9."""
    got = [{"perfect": 1, "wrong_perfect": 0}] * 3 + [{"perfect": 0, "wrong_perfect": 1}] + \
          [{"perfect": 0, "wrong_perfect": 0}] * 3
    counted = L.pct(sum(report.no_command(g, "perfect", "wrong_perfect") for g in got), len(got))
    assert counted == 42.9
    assert round(100.0 - L.pct(3, 7) - L.pct(1, 7), 1) == 42.8


def test_side_by_side_rows_carry_their_own_no_command_share(tmp_path):
    made_up_run(tmp_path)
    rep = report.build(tmp_path)
    rows = report.side_by_side(rep)
    assert rows and all(len(r) == 5 for r in rows)
    for name, _, right, wrong, nothing in rows:
        assert abs(right + wrong + nothing - 100.0) <= 0.11, name      # three rounded shares, each off by < 0.05
    assert all(r[4] == 0.0 for r in rows[:len(rep["have"])])           # the systems we have always give a command


def test_report_reads_picks_and_a_perfect_picker_is_never_worse(tmp_path):
    rows = made_up_run(tmp_path)
    options = L.load_options(tmp_path)
    ids = L.ids_by(options)
    probs = L.load_probs(tmp_path, options, "V")
    todo = menus.menus_for(options, probs, ids["val"], ids["all"])
    assert todo and all(len(m["menu"]) >= 1 for m in todo)
    rng = random.Random(9)
    picks = []
    for m in todo:
        right = L.truth_keys(options[m["id"]]["k8"])
        on_menu = [k for k in m["menu"] if k in right]
        pick = on_menu[0] if on_menu and rng.random() < 0.7 else rng.choice(m["menu"] + [L.NONE, ""])
        picks.append({"id": m["id"], "menu_key": L.menu_key(m["menu"]), "pick": pick})
    full = [{"id": o["id"], "menu_key": L.menu_key(c["key"] for c in o["k8"]), "pick": L.NONE} for o in rows if o["k8"]]
    seen = {(p["id"], p["menu_key"]) for p in picks}
    L.write_jsonl(tmp_path / "picks.jsonl", picks + [p for p in full if (p["id"], p["menu_key"]) not in seen])
    rep = report.build(tmp_path)
    for name in ("asks~40%", "asks~20%"):
        for key in ("main", "anyway"):
            b = rep["readings"]["V"][name][key]
            assert "not_picked" not in b and b["picked_right"] <= b["perfect_right"]
            assert b["R_vs_perfect"]["diff_pts"] <= 0
    lv = rep["scores"]["V"]["levels"]["90%"]
    assert lv["right_perfect"] <= rep["ceiling"]["test"]                     # no menu beats what the samples hold
    assert lv["anyway"]["right_perfect"] >= lv["right_perfect"]
    assert "always_ask" in rep and "simulated picker" in report.render(rep)


def test_letter_scores_enter_the_report_when_they_cover_every_row(tmp_path):
    rows = made_up_run(tmp_path)
    rng = random.Random(11)
    scored = []
    for o in rows:
        if o["k8"]:
            raw = [rng.random() for _ in range(len(o["k8"]) + 1)]
            p = {c["key"]: x / sum(raw) for c, x in zip(o["k8"], raw)}
            p[L.NONE] = raw[-1] / sum(raw)
            scored.append({"id": o["id"], "p": p, "letter_mass": [0.25, 0.75]})
    L.write_jsonl(tmp_path / "mcqa_served.jsonl", scored[:-1])
    assert "M_served" in report.build(tmp_path)["missing_scores"]            # one row short: not used
    L.write_jsonl(tmp_path / "mcqa_served.jsonl", scored)
    rep = report.build(tmp_path)
    assert "M_served" in rep["scores"] and set(rep["E"]) == {"M_served"} and "M_served" in rep["readings"]
    assert rep["scores"]["M_served"]["ranking"]["letter_mass"] == 0.5 and rep["scores"]["V"]["ranking"]["letter_mass"] is None
    assert "50.0%" in report.render(rep)


# ------------------------------------------------------------ post hoc: the open question in place of the menu

def asked_base(real, direct=0, dialogue=True, pick=0):
    return {"direct": direct, "real": real, "placebo": direct, "dialogue": dialogue, "pick_one": pick}


def test_after_the_open_question_a_row_comes_to_its_dialogue():
    assert open_question.after_question(asked_base(real=1, direct=0)) == (1, 1)
    assert open_question.after_question(asked_base(real=0, direct=1)) == (0, 1)
    # a question that came back empty: the row is answered directly, and no question was asked
    assert open_question.after_question(asked_base(real=0, direct=1, dialogue=False)) == (1, 0)


def test_the_open_question_replaces_the_menu_and_keeps_a_lone_answer():
    rows = {"lone_right": {"action": "answer", "perfect": 1}, "lone_wrong": {"action": "answer", "perfect": 0},
            "menu": {"action": "ask", "perfect": 0}, "none_only": {"action": "abstain", "perfect": 0}}
    options = {"lone_right": {"base": asked_base(real=0)}, "lone_wrong": {"base": asked_base(real=1)},
               "menu": {"base": asked_base(real=1)}, "none_only": {"base": asked_base(real=1)}}
    ids = list(rows)
    nothing = open_question.with_open_question(rows, options, False)
    assert nothing["lone_right"] == {"right": 1, "asked": 0, "wrong": 0, "nothing": 0}      # the dialogue is not read
    assert nothing["lone_wrong"] == {"right": 0, "asked": 0, "wrong": 1, "nothing": 0}
    assert nothing["menu"] == {"right": 1, "asked": 1, "wrong": 0, "nothing": 0}            # where the menu failed
    assert nothing["none_only"] == {"right": 0, "asked": 0, "wrong": 0, "nothing": 1}
    assert open_question.rates(nothing, ids) == {"asks": 25.0, "right": 50.0, "wrong": 25.0, "nothing": 25.0}
    asked = open_question.with_open_question(rows, options, True)
    assert asked["none_only"] == {"right": 1, "asked": 1, "wrong": 0, "nothing": 0}
    assert {i for i in ids if asked[i] != nothing[i]} == {"none_only"}
    assert open_question.rates(asked, ids) == {"asks": 50.0, "right": 75.0, "wrong": 25.0, "nothing": 0.0}
    for ended in (nothing, asked):
        assert all(e["right"] + e["wrong"] + e["nothing"] == 1 for e in ended.values())     # a row ends one way


def test_yes_or_ask_answers_on_a_yes_and_asks_otherwise():
    options = {
        "yes_right": {"k8": [opt("a", right=1, v=1.5), opt("b", v=0.2)], "base": asked_base(real=0)},
        "yes_wrong": {"k8": [opt("a", right=1, v=0.1), opt("b", v=0.9)], "base": asked_base(real=1)},
        "no": {"k8": [opt("a", right=1, v=-0.3)], "base": asked_base(real=0)},      # a right option, but the verifier says no
        "no_option": {"k8": [], "base": asked_base(real=1)},
        "no_dialogue": {"k8": [opt("a", v=-2.0)], "base": asked_base(real=0, direct=1, dialogue=False)}}
    got = open_question.yes_or_ask(options, "k8")
    assert got == {"yes_right": (1, 0), "yes_wrong": (0, 0), "no": (0, 1), "no_option": (1, 1), "no_dialogue": (1, 0)}
    # the half that asks nothing is "answer only on a yes": the same rows get a command, and the same ones are right
    for i, o in options.items():
        action, menu, _ = L.decide(L.probs_v(o["k8"]), 0.0)
        assert (action == "answer") == (i in ("yes_right", "yes_wrong"))


def test_by_action_reads_every_ending_of_each_group():
    k8 = {"a1": [opt("x", right=1, v=2.0)], "a2": [opt("x", v=2.0)],
          "q1": [opt("x", right=1, v=0.1), opt("y", v=0.4)], "n1": []}
    probs = {i: L.probs_v(o) for i, o in k8.items()}
    rows = {"a1": {"action": "answer", "perfect": 1, "picked": 1}, "a2": {"action": "answer", "perfect": 0, "picked": 0},
            "q1": {"action": "ask", "perfect": 1, "picked": None}, "n1": {"action": "abstain", "perfect": 0, "picked": 0}}
    options = {"a1": {"base": asked_base(real=0, direct=1, pick=1)}, "a2": {"base": asked_base(real=1)},
               "q1": {"base": asked_base(real=1, pick=1)}, "n1": {"base": asked_base(real=1)}}
    got = open_question.by_action(rows, options, k8, probs, list(rows))
    assert [got[a]["rows"] for a in ("answer", "ask", "abstain")] == [2, 1, 1]
    paired = got["answer"].pop("open_vs_best")                  # a1: best right, dialogue wrong; a2: the reverse
    assert (paired["gained"], paired["lost"], paired["diff_pts"], paired["verdict"]) == (1, 1, 0.0, "tied")
    assert got["answer"] == {"rows": 2, "share": 50.0, "has_right": 50.0, "open_question": 50.0, "best_option": 50.0,
                             "direct": 50.0, "pick_only": 50.0, "menu_perfect": 50.0, "menu_picked": 50.0}
    assert got["ask"]["best_option"] == 0.0 and got["ask"]["menu_perfect"] == 100.0       # the best-scored one is wrong
    assert got["ask"]["open_question"] == 100.0 and got["ask"]["menu_picked"] is None     # that menu was never picked from
    assert got["abstain"]["has_right"] == 0.0 and got["abstain"]["best_option"] == 0.0 and got["abstain"]["open_question"] == 100.0
    empty = open_question.by_action(rows, options, k8, probs, ["a1"])["ask"]
    assert empty["rows"] == 0 and empty["open_question"] is None and empty["menu_picked"] is None
    assert empty["open_vs_best"] is None


def test_the_post_hoc_section_end_to_end(tmp_path):
    rows = made_up_run(tmp_path)
    rng = random.Random(3)
    for r in rows:                                               # dialogues that differ from the single answer
        r["base"]["real"] = int(rng.random() < 0.5)
    L.write_jsonl(tmp_path / "options.jsonl", rows)
    rep = report.build(tmp_path)
    q = rep["open_question"]
    json.dumps(rep, default=str)
    assert set(q["systems"]) == {"V"} and q["no_dialogue"] == {"val": 0, "test": 0}
    assert q["every_row"]["test"]["asks"] == 100.0
    ids = L.ids_by(L.load_options(tmp_path))
    for name, e in q["systems"]["V"].items():
        nothing, asked = e["variants"]["nothing"], e["variants"]["asked"]
        assert nothing["asks"] == e["menu_asks"]                 # every row has a dialogue: it asks where the menu did
        assert asked["nothing"] == 0.0 and asked["asks"] >= nothing["asks"] and asked["right"] >= nothing["right"]
        assert nothing["nothing"] == rep["scores"]["V"]["levels"][name]["abstains"]
        for v in (nothing, asked):
            assert abs(v["right"] + v["wrong"] + v["nothing"] - 100.0) <= 0.11
            assert set(v["vs"]) == set(rep["have"]) and set(v["vs_menu"]) == {"perfect"}      # no picks on disk
            assert all(c["verdict"] in ("helps", "hurts", "tied") for c in v["vs"].values())
        for sp in ("test", "val"):
            assert sum(a["rows"] for a in e["by_action"][sp].values()) == len(ids[sp])
    for kind in ("k8", "t8"):
        y = q["yes_or_ask"][kind]
        assert set(y) == {"test", "untouched", "choosing"} and y["test"]["rows"] == len(ids["test"])
        top = rep["top_only"][{"k8": "options by sandbox result (failed samples dropped)",
                               "t8": "options by command text (nothing executed)"}[kind]]
        assert y["test"]["asks"] == top["nothing"]               # it asks exactly where "answer only on a yes" gave nothing
        assert y["test"]["right"] >= top["right"]
    text = report.render(rep)
    assert "## KnowNo's trigger with the open question in place of the menu (post hoc)" in text
    assert "Not pre-registered. Added on 2026-11-14, after the run" in text
    assert text.index("## No questions at all") < text.index("## KnowNo's trigger with the open question") \
        < text.index("## Other readings")                        # the two post-hoc sections sit together


def test_no_post_hoc_section_when_the_rows_carry_no_dialogue(tmp_path):
    rows = made_up_run(tmp_path)
    for r in rows:
        del r["base"]["real"]
    L.write_jsonl(tmp_path / "options.jsonl", rows)
    rep = report.build(tmp_path)
    assert "open_question" not in rep and "open question in place of the menu" not in report.render(rep)


def test_post_hoc_intervals_take_as_many_resamples_as_the_pre_registered_ones():
    assert POST_HOC_BOOT == inspect.signature(L.compare).parameters["n_boot"].default == 10000


# ------------------------------------------------------------ the run's own files, where present

def test_driver_parses():
    assert subprocess.run(["bash", "-n", str(HERE / "run.sh")]).returncode == 0


def test_prompts_do_not_touch_the_fixed_prompt():
    from prompt import SYSTEM_TEXT
    assert picker.PICK_SYSTEM != SYSTEM_TEXT and mcqa.MCQA_SYSTEM != SYSTEM_TEXT
    for src in ("picker.py", "mcqa.py", "menus.py", "report.py", "knowno_lib.py", "prep.py", "open_question.py"):
        text = (HERE / src).read_text(encoding="utf-8")
        assert "run_vim" not in text and "enable_thinking\"] = True" not in text      # nothing here executes a command


def test_real_options_are_consistent():
    path = L.RUN / "options.jsonl"
    if not path.exists():
        pytest.skip("%s not present" % path)
    rows = L.load_jsonl(path)
    assert len({o["id"] for o in rows}) == len(rows)
    for o in rows:
        assert sum(c["right"] for c in o["k8"]) <= 1 and len(o["k8"]) <= 8
        assert sum(c["n"] for c in o["k8"]) + o["failed8"] == 8
        assert bool(L.truth_keys(o["k8"])) == any(c["right"] for c in o["t8"])    # by result and by text agree
        assert o["base"]["pick_one"] in (0, 1) and o["base"]["rule_one"][1] in (0, 1)
