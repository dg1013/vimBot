"""KnowNo on the trained 27B: what differs from the 4B's run, on made-up rows (no GPU, no data).

    python -m pytest scripts/knowno27b
"""
import pathlib
import random
import subprocess
import sys
import types

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import by_category                                                # noqa: E402
import k27                                                        # noqa: E402
import mcqa27                                                     # noqa: E402
import menus27                                                    # noqa: E402
import prep27                                                     # noqa: E402
import report27                                                   # noqa: E402

L, mcqa, prep, report = k27.L, k27.mcqa, k27.prep, k27.report
import open_question                                              # noqa: E402  scripts/knowno's, on the path by k27
import report4b as R4                                             # noqa: E402
import verifier_lib                                               # noqa: E402


@pytest.fixture(autouse=True)
def few_resamples_for_the_open_question(monkeypatch):
    """On made-up rows 200 resamples per interval run the same code as the 10,000 a real report takes."""
    monkeypatch.setattr(open_question, "N_BOOT", 200)


def opt(key, right=0, v=0.0, n=1, rep=("ex", "d")):
    return {"key": key, "n": n, "rep": list(rep), "right": right, "v": v, "members": [[rep[0], rep[1], n]]}


def made_up_run(tmp_path, n=120, seed=7):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        m = rng.choice([0, 1, 1, 1, 2, 3])
        opts = [opt("r%d_%d" % (i, j), v=rng.gauss(-0.5, 2), n=rng.randint(1, 4), rep=("ex", "%dd" % (j + 1)))
                for j in range(m)]
        if opts and rng.random() < 0.65:
            max(opts, key=lambda o: o["v"] + rng.gauss(0, 1.5))["right"] = 1
        split = "val" if i < n // 2 else "test"
        right = int(bool(opts) and rng.random() < 0.5)
        rows.append({"id": "row%03d" % i, "split": split, "tier": rng.choice(["T1", "T2", "T3"]),
                     "part": "test" if split == "test" else ("choosing" if i % 2 else "untouched"),
                     "base": {"direct": right, "real": int(rng.random() < 0.5), "placebo": right, "dialogue": True,
                              "rule_one": [right, int(rng.random() < 0.4)], "rule_mean": [right, 0.4],
                              "gate_one": [right, int(rng.random() < 0.2)], "gate_mean": right,
                              "pick_one": right, "top8": 5},
                     "k8": opts, "t8": opts, "k32": opts, "failed8": 0})
    L.write_jsonl(tmp_path / "options.jsonl", rows)
    return rows


# ------------------------------------------------------------ the names

def test_the_27bs_names_hold_inside_and_the_4bs_come_back():
    before = (L.RUN, L.SCORES, L.MATCH, mcqa.MODEL, mcqa.SERVED_ADAPTER, mcqa.BATCH_MAX, report.NAMES, report.MATCHED,
              report.TEXT, report.PICKED_SCORES, report.have_now, R4.rows_a, verifier_lib.load_policy_merged)
    assert L.MATCH == (0.40, 0.20) and mcqa.MODEL == "qwen3.5-4b" and report.TEXT["student"] == "the served 4B"
    with k27.the_27b():
        assert L.RUN == k27.RUN and L.RUN.name == "knowno27b_2026-11-14"
        assert L.MATCH == (0.431, 0.246) and L.SCORES == ("V", "M_served", "F")
        assert mcqa.MODEL == "qwen3.5-27b" and mcqa.SERVED_ADAPTER == k27.ADAPTER and mcqa.BATCH_MAX == 1
        assert verifier_lib.load_policy_merged is k27.load_27b and R4.rows_a is k27.rows_27b
        assert report.TEXT["student"] == "the trained 27B" and report.PICKED_SCORES == ("V", "M_served")
        assert [name for name, _ in report.MATCHED] == ["asks~43%", "asks~25%"]
        assert report.have_now is k27.have_now
    after = (L.RUN, L.SCORES, L.MATCH, mcqa.MODEL, mcqa.SERVED_ADAPTER, mcqa.BATCH_MAX, report.NAMES, report.MATCHED,
             report.TEXT, report.PICKED_SCORES, report.have_now, R4.rows_a, verifier_lib.load_policy_merged)
    assert all(a is b for a, b in zip(before, after))


def test_the_4bs_names_come_back_after_a_failure():
    with pytest.raises(RuntimeError):
        with k27.the_27b():
            raise RuntimeError("a stage died")
    assert L.MATCH == (0.40, 0.20) and mcqa.MODEL == "qwen3.5-4b" and report.TEXT["student"] == "the served 4B"


def test_every_word_the_4bs_report_can_say_has_a_27b_version():
    assert set(k27.TEXT) == set(report.TEXT)
    assert set(k27.NAMES) == set(report.NAMES)
    for key, words in k27.TEXT.items():
        assert "4B" not in words and "post hoc" not in words and "Not pre-registered" not in words, key


def test_the_rule_is_not_called_deployed_on_the_27b(tmp_path):
    made_up_run(tmp_path)
    options = L.load_options(tmp_path)
    theirs, ours = report.have_now(options), k27.have_now(options)
    assert list(ours) == ["the single answer", "the verifier's pick, no question", "the 5-of-8 rule",
                          "the verifier-gated ask"]
    assert list(ours.values()) == list(theirs.values())           # the same systems, row for row
    assert {rival for _, rival in k27.MATCHED} <= set(ours)


# ------------------------------------------------------------ the rows

def test_the_rows_are_the_27bs_by_its_own_loader(monkeypatch):
    seen = {}

    def trained_rows(cases):
        seen["cases"] = cases
        return {"a row": {"id": "a row"}}
    monkeypatch.setattr(R4.F, "trained_rows", trained_rows)
    assert k27.rows_27b("the 4B arm's folder, not read", {"val": [], "test": []}) == {"a row": {"id": "a row"}}
    assert seen["cases"] == {"val": [], "test": []}


def test_prep_reads_the_27bs_rows(monkeypatch):
    seen = []
    monkeypatch.setattr(prep, "main", lambda argv=None: seen.append((argv, R4.rows_a, L.RUN)) or 0)
    assert prep27.main(["--run", "x"]) == 0
    assert seen == [(["--run", "x"], k27.rows_27b, k27.RUN)]


# ------------------------------------------------------------ the scorer

def test_the_scorer_is_nf4_with_the_adapter_unmerged(monkeypatch):
    calls = []

    class Model:
        def eval(self):
            calls.append("eval")

        def merge_and_unload(self):                              # merging into 4-bit weights would requantize them
            raise AssertionError("the adapter must stay a LoRA")

    def load_base(reg, load_in_4bit=False):
        calls.append(("base", reg, load_in_4bit))
        return Model()

    def patched_load_base(orig):
        calls.append("embedding to RAM")
        return orig

    class PeftModel:
        @staticmethod
        def from_pretrained(model, path):
            calls.append(("adapter", path))
            return model

    monkeypatch.setitem(sys.modules, "train_27b", types.SimpleNamespace(patched_load_base=patched_load_base))
    monkeypatch.setitem(sys.modules, "baseline", types.SimpleNamespace(load_base=load_base))
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(PeftModel=PeftModel))
    reg = {"hf_id": "made/up"}
    assert isinstance(k27.load_27b(reg, k27.ADAPTER), Model)
    assert calls == ["embedding to RAM", ("base", reg, True), ("adapter", str(k27.ADAPTER)), "eval"]
    del calls[:]
    k27.load_27b(reg, None)
    assert calls == ["embedding to RAM", ("base", reg, True), "eval"]


def test_mcqa27_scores_with_the_27b_into_the_served_file(monkeypatch):
    seen = []
    monkeypatch.setattr(mcqa, "main", lambda argv: seen.append(
        (argv, mcqa.MODEL, mcqa.SERVED_ADAPTER, mcqa.BATCH_MAX, verifier_lib.load_policy_merged)) or 0)
    assert mcqa27.main(["--run", "x", "--limit", "8"]) == 0
    assert seen == [(["--scorer", "served", "--run", "x", "--limit", "8"], "qwen3.5-27b", k27.ADAPTER, 1, k27.load_27b)]
    assert mcqa.MODEL == "qwen3.5-4b"


# ------------------------------------------------------------ the levels, the menus, the report

def test_matched_levels_aim_at_the_27bs_own_systems(tmp_path):
    made_up_run(tmp_path)
    options = L.load_options(tmp_path)
    ids = L.ids_by(options)
    k8 = {i: o["k8"] for i, o in options.items()}
    probs = L.load_probs(tmp_path, options, "V")
    assert list(L.system_levels(ids["val"], k8, probs)) == ["70%", "80%", "90%", "asks~40%", "asks~20%"]
    with k27.the_27b():
        levels = L.system_levels(ids["val"], k8, probs)
        assert list(levels) == ["70%", "80%", "90%", "asks~43%", "asks~25%"]
        assert levels["asks~43%"] == L.matched_eps(ids["val"], k8, probs, 0.431)


def test_menus27_writes_the_27bs_levels(tmp_path):
    made_up_run(tmp_path)
    assert menus27.main(["--run", str(tmp_path), "--tier", "v"]) == 0
    got = L.load_jsonl(tmp_path / "menus_v.jsonl")
    options = L.load_options(tmp_path)
    ids = L.ids_by(options)
    with k27.the_27b():
        want = menus27.menus.menus_for(options, L.load_probs(tmp_path, options, "V"), ids["val"], ids["all"])
    assert [(m["id"], m["menu"]) for m in got] == [(m["id"], m["menu"]) for m in want] and got


def test_report27_says_whose_rows_these_are_and_what_was_registered(tmp_path):
    made_up_run(tmp_path)
    assert report27.main(["--run", str(tmp_path)]) == 0
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "of each row of the trained 27B" in text and "served 4B" not in text and "deployed" not in text
    assert "closest to 43.1% or to 24.6%" in text
    assert "## O: KnowNo's trigger with the open question in place of the menu" in text
    assert "Pre-registered (readings O and Y)" in text and "## W: no questions at all" in text
    assert "post hoc" not in text and "Not pre-registered" not in text
    assert "M, the base 27B's letters" not in text               # not run, so not reported as missing either
    assert "Not in this report yet:** M, the trained 27B's letters" in text
    with k27.the_27b():
        rep = report.build(tmp_path)
        assert report.headline(rep).startswith("report: V matched to 43% questions")
    assert set(rep["readings"]["V"]) == {"asks~43%", "asks~25%"}
    assert [e["rival"] for e in rep["readings"]["V"].values()] == ["the 5-of-8 rule", "the verifier-gated ask"]
    assert set(rep["open_question"]["systems"]["V"]) == {"asks~43%", "asks~25%"}
    assert set(rep["scores"]) == {"V", "F"} and rep["missing_scores"] == ["M_served"]


# ------------------------------------------------------------ the picker's misses by category

def test_misses_are_counted_per_category_on_rows_that_showed_the_right_option(tmp_path):
    def row(i, split, opts):
        return {"id": i, "split": split, "k8": opts}
    options = {
        "a": row("a", "val", [opt("a1", right=1), opt("a2")]),      # took the right one
        "b": row("b", "val", [opt("b1", right=1), opt("b2")]),      # took the other
        "c": row("c", "val", [opt("c1", right=1)]),                 # said "none of these"
        "d": row("d", "val", [opt("d1", right=1)]),                 # named no letter: no command either way
        "e": row("e", "val", [opt("e1")]),                          # no right option to miss
        "f": row("f", "val", [opt("f1", right=1)]),                 # its menu was never put to the picker
        "g": row("g", "test", [opt("g1", right=1)]),                # another split
        "h": row("h", "val", [opt("h1", right=1)]),
    }
    picks = {("a", L.menu_key(["a1", "a2"])): "a1", ("b", L.menu_key(["b1", "b2"])): "b2",
             ("c", "c1"): L.NONE, ("d", "d1"): "", ("e", "e1"): "e1", ("g", "g1"): L.NONE, ("h", "h1"): "h1",
             ("a", "a1"): L.NONE}                                   # a smaller menu of the same row is not the full one
    category = {"a": "global", "b": "global", "c": "global", "d": "join", "e": "join", "f": "join", "g": "join",
                "h": "sort-uniq"}
    got = by_category.by_category(options, picks, category)
    assert got == [{"category": "join", "shown": 1, "taken": 0, "another": 0, "none": 1},
                   {"category": "global", "shown": 3, "taken": 1, "another": 1, "none": 1},
                   {"category": "sort-uniq", "shown": 1, "taken": 1, "another": 0, "none": 0}]
    assert by_category.by_category(options, picks, category, "test") == [
        {"category": "join", "shown": 1, "taken": 0, "another": 0, "none": 1}]
    text = by_category.render(got, "val", tmp_path)
    assert "| global | 3 | 66.7% | 1 | 1 |" in text and "| all | 5 | 60.0% | 1 | 2 |" in text
    assert by_category.render([], "val", tmp_path).count("\n|") == 2      # the header alone, and no division by zero


# ------------------------------------------------------------ the driver and the files

def test_driver_parses_and_every_step_has_a_branch():
    path = HERE / "run.sh"
    assert subprocess.run(["bash", "-n", str(path)]).returncode == 0
    text = path.read_text(encoding="utf-8")
    steps = text.split('STEPS=${STEPS:-"', 1)[1].split('"', 1)[0].split()
    assert steps == ["prep", "mcqa_smoke", "pick_full", "menus_v", "pick_v", "mcqa_served", "menus_m_served",
                     "pick_m_served", "report"]
    for s in steps:
        assert "has %s" % s in text, s
    assert "menus.py" not in text.split("chain27()", 1)[1]        # menus.py alone would aim at the 4B's rates


def test_nothing_here_executes_a_command_or_turns_thinking_on():
    for src in ("k27.py", "prep27.py", "mcqa27.py", "menus27.py", "report27.py", "by_category.py"):
        text = (HERE / src).read_text(encoding="utf-8")
        assert "run_vim" not in text and "enable_thinking" not in text, src


def test_real_options_are_the_27bs():
    path = k27.RUN / "options.jsonl"
    if not path.exists():
        pytest.skip("%s not present" % path)
    rows = L.load_jsonl(path)
    assert len({o["id"] for o in rows}) == len(rows)
    for o in rows:
        assert sum(c["right"] for c in o["k8"]) <= 1 and len(o["k8"]) <= 8
        assert sum(c["n"] for c in o["k8"]) + o["failed8"] == 8
        assert "real" in o["base"] and "dialogue" in o["base"]
