#!/usr/bin/env python3
"""Difficulty-gated GRPO straight from the SFT adapter, against the served two-round chain, by
its pre-registered rules. CPU only: reads the files the driver writes,
writes sft_gated.md and sft_gated.json in the run folder, and works on partial results (a
verdict waits for both seeds).

Greedy readings, each the gated round from the SFT adapter (two seeds, pooled by the OPD rule)
against a comparator, on the 295 val rows never used for choosing (primary) and all 545:

    S    against the served 4B (SFT -> GRPO run 1 -> one gated round)          primary
    G    against its start, the SFT adapter                                    sanity
    E    against the ungated control rounds, same start and budget, by seed    secondary, if they ran
    E1   against GRPO run 1, one ungated round from the same start             descriptive

Also: the verifier's pick and a right answer among 8 samples against the served 4B's samples
(secondary), the test v2 single answer against the served 4B (reporting only), and the rounds'
training-side readings beside the chain's two rounds. Post hoc (2026-11-24, descriptive): the four recipes
side by side (SFT alone, SFT + GRPO, SFT + one gated round, the served chain), on the untouched val rows and
test v2 together. The sandbox runs each sampled command once,
for the table of how the 8 samples agree; those runs are measurement only and are cached under agree/.

    python scripts/grpo_sft_gated/report.py
"""
import importlib.util
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = load("opd27b_report", REPO / "scripts" / "opd27b" / "report.py")     # exec_rows(), fmt()
K, F, C = R.K, R.F, R.C            # call(): the conjunction rule; pooled(); compare(), untouched_ids(), pct()
D = load("grpo_discount_report", REPO / "scripts" / "grpo_discount" / "report.py")   # sampled(), agreement(),
                                                                                       # describe(), history_window()
RUN = REPO / "runs" / "grpo_sft_gated_2026-11-23"
SEEDS = (42, 7)
BOOT_SEED = 20261123
SUBSET_ROWS = 250
STEP0_TOLERANCE_ROWS = 2
STACK_AGREEMENT = 0.97      # the served adapter re-measured must give the recorded verdict on this share of val
SERVED = "runs/qwen3.5-4b-grpo-gated-leg2"   # the served adapter's val rows on this stack: leg 2 chose step 0;
                                             # the comparator of every S reading since 2026-11-04
SERVED_TEST = "runs/remeasure_2026-09-25/v2/qwen3.5-4b-grpo-gated__fla-kernels/exec_test.jsonl"   # 54.3%
CHAIN = {"grpo1": ("runs/qwen3.5-4b-grpo", "GRPO run 1 (ungated, from the SFT adapter)"),
         "served": ("runs/qwen3.5-4b-grpo-gated", "the gated round from run 1 (the served 4B)")}
TEST_REFS = (("sft", "the SFT start"), ("grpo1", "GRPO run 1"))   # test v2 re-measured on this stack, 2026-11-24
CHAIN_STEPS = (("sft", "grpo1", "GRPO run 1 over the SFT start"),
               ("grpo1", "served", "the gated round over run 1 (the served 4B)"),
               ("sft", "served", "both rounds over the SFT start"))
RECIPES = (("sft", "SFT alone"), ("grpo1", "SFT + GRPO (run 1)"), ("gated", "SFT + one gated round (seeds 42 / 7)"),
           ("served", "SFT + GRPO + gated (the served 4B)"))          # post hoc side by side, 2026-11-24
RECIPE_PAIRS = (("sft", "grpo1", "SFT + GRPO over SFT alone"),        # arm minus base
                ("grpo1", "served", "the served 4B over SFT + GRPO"),
                ("sft", "served", "the served 4B over SFT alone"),
                ("sft", "gated", "one gated round over SFT alone (G's comparison)"),
                ("grpo1", "gated", "one gated round against SFT + GRPO (E1's)"),
                ("served", "gated", "one gated round against the served 4B (S's)"))
TIERS = ("T1", "T2", "T3")
WINDOW_KEYS = ("reward_state/match", "reward_state/all_match_groups", "reward_state/no_match_groups",
               "reward_state/zero_signal_groups", "reward_state/distinct_commands", "reward_state/keys_share",
               "entropy")
GREEDY = (("S", "S: gated from SFT vs the served 4B (primary)"),
          ("G", "G: gated from SFT vs its SFT start (sanity)"),
          ("E", "E: gated vs the ungated control, same start and budget (secondary)"),
          ("E1", "E1: gated from SFT vs GRPO run 1 (descriptive)"))
SAMPLED = (("pick", "the verifier's pick among 8 samples"), ("any8", "a right answer among the 8 samples"))
MEANING = {
    "S": {"helps": ("One gated round from the SFT adapter beats the served chain, which spent two rounds. The "
                    "adapter is a candidate to replace the served 4B; the swap is a separate decision, and the test v2 "
                    "row below is reporting only."),
          "tied": ("One gated round from the SFT adapter is level with the served two-round chain at this "
                   "resolution (the pooled interval above), so the chain's first, ungated round bought nothing "
                   "measurable. Gating from the first round becomes the recipe for an RL stage from an SFT start. "
                   "The served adapter stays: there is no measured gain to swap for."),
          "hurts": ("The served two-round chain beats one gated round from the SFT adapter: its first round added "
                    "something one gated round did not. The served adapter and the chain stay.")},
    "G": {"helps": "The round learned from its start, as every first RL round on the 4B has.",
          "tied": ("The round did not move its start: S and E are read with that in mind, and the round is looked "
                   "at before anything else is concluded."),
          "hurts": ("The round lost ground from its start: S and E are read with that in mind, and the round is "
                    "looked at before anything else is concluded.")},
    "E": {"helps": ("From the same start at the same budget, the gate beat the original sampler: the first matched "
                    "evidence that gating itself raises held-out accuracy on the 4B."),
          "tied": ("From the same start at the same budget, the gate and the original sampler are level: the "
                   "2026-09-15 gated round's gain cannot be credited to the gate rather than to its extra epoch."),
          "hurts": ("From the same start at the same budget, the original sampler beat the gate: as tied, and the "
                    "gate cost held-out accuracy.")},
}


def arm_folder(seed):
    return "runs/qwen3.5-4b-sft-gated-s%d" % seed


def control_folder(seed):
    return "runs/qwen3.5-4b-sft-ungated-s%d" % seed


def ref_folder(name):
    return "runs/grpo_sft_gated_2026-11-23/ref/%s" % name


def sample_paths(name):
    return D.sample_paths(name, RUN)


def meaning(reading, verdict):
    return MEANING.get(reading, {}).get(verdict)


def exec_file(path):
    """{match, valid} by id from one exec log, or None."""
    p = REPO / path
    if not p.exists():
        return None
    rows = C.load_jsonl(str(p))
    return {"match": {r["id"]: int(bool(r["match"])) for r in rows},
            "valid": {r["id"]: int(bool(r["valid"])) for r in rows}}


def describe(a, ids, clean, tier):
    return {"untouched_pct": C.pct(sum(a["match"][i] for i in clean), len(clean)),
            "full_pct": C.pct(sum(a["match"][i] for i in ids), len(ids)),
            "valid_pct": C.pct(sum(a["valid"][i] for i in ids), len(ids)),
            "tokens": round(a["tokens"], 1) if a.get("tokens") else None,
            "tiers": {t: C.pct(sum(a["match"][i] for i in ids if tier[i] == t),
                               sum(tier[i] == t for i in ids)) for t in TIERS}}


def pair(base, arm, ids, clean):
    return {key: C.compare(base, arm, rows, seed=BOOT_SEED) for rows, key in ((clean, "untouched"), (ids, "all"))}


def pool(b42, a42, b7, a7, ids, clean):
    return {key: F.pooled(b42, a42, b7, a7, rows, seed=BOOT_SEED) for rows, key in ((clean, "untouched"), (ids, "all"))}


def mixed_share(window):
    """1 - all-right - none-right: the share of groups whose samples disagree on correctness."""
    am, nm = window.get("reward_state/all_match_groups"), window.get("reward_state/no_match_groups")
    if not am or not nm:
        return None
    return [round(1 - a - n, 3) if a is not None and n is not None else None for a, n in zip(am, nm)]


def round_facts(folder):
    """A round's selection, gate shelves and training-side readings (first and last 100 steps)."""
    d = REPO / folder
    hist = d / "eval_history.jsonl"
    if not hist.exists():
        return None
    evals = C.load_jsonl(str(hist))
    best = max(evals, key=lambda e: (e["exec_match_pct"], -e["step"]))
    out = {"step0_rows": next((e["exec_match"] for e in evals if e["step"] == 0), None),
           "best_step": best["step"], "best_subset_pct": best["exec_match_pct"],
           "last_eval": [evals[-1]["step"], evals[-1]["exec_match_pct"]], "finished": (d / "grpo_val.json").exists()}
    if out["finished"]:
        tr = json.loads((d / "grpo_val.json").read_text(encoding="utf-8"))["training"]
        out["best_step"], out["best_subset_pct"] = tr["best_step"], tr["best_subset_exec_match_pct"]
        out["train_hours"] = round(tr["train_seconds"] / 3600, 2)
    if (d / "gate_history.json").exists():
        gate = json.loads((d / "gate_history.json").read_text(encoding="utf-8"))
        out["shelves_start"], out["shelves_end"] = gate["initial_shelves"], gate["final_shelves"]
        out["shelves_chosen"] = next((r["shelves"] for r in gate["refreshes"] if r["step"] == out["best_step"]),
                                     gate["initial_shelves"])
        if gate["refreshes"]:
            out["book_fuel"] = [round(gate["refreshes"][i]["expected_fuel_all"], 3) for i in (0, -1)]
    out["resumed_at"] = sorted(int(f.stem.split("-")[-1]) for f in d.glob("train_config.resume-*.json"))
    window = D.history_window(folder, WINDOW_KEYS)
    if window is not None:
        window["mixed"] = mixed_share(window)
    out["training"] = window
    return out


def greedy_readings(rep, gated, bases, ids, clean):
    for name, base in bases.items():
        if base is None:
            continue
        for s in SEEDS:
            if gated[s] is not None and base[s] is not None:
                rep["readings"].setdefault(name, {})["s%d" % s] = pair(base[s]["match"], gated[s]["match"], ids, clean)
        if all(gated[s] is not None and base[s] is not None for s in SEEDS):
            rep["pooled"][name] = pool(base[42]["match"], gated[42]["match"], base[7]["match"], gated[7]["match"],
                                       ids, clean)
            one = rep["readings"][name]
            rep["verdict"][name] = K.call(rep["pooled"][name]["untouched"], one["s42"]["untouched"],
                                          one["s7"]["untouched"])


def sampled_readings(rep, gated, served, ids, clean, cases):
    out = rep["sampled"]
    agree_dir = RUN / "agree"
    served_s = D.sampled(D.SERVED, ids)
    if served_s is not None:
        out["arms"]["served"] = D.describe(served_s, D.agreement("served", D.SERVED["samples"], served_s["probe"], cases,
                                                                 cache_dir=agree_dir), served, ids, clean)
    arms = {}
    for s in SEEDS:
        name = "gated-s%d" % s
        paths = sample_paths(name)
        arms[s] = D.sampled(paths, ids)
        if arms[s] is None:
            continue
        if arms[s]["k_mismatch"]:
            rep["notes"].append("%s: on %d rows the examples and the samples disagree on whether any sample is right"
                                % (name, arms[s]["k_mismatch"]))
        out["arms"][name] = D.describe(arms[s], D.agreement(name, paths["samples"], arms[s]["probe"], cases,
                                                            cache_dir=agree_dir), gated[s], ids, clean)
    if served_s is None:
        return
    for reading, _ in SAMPLED:
        for s in SEEDS:
            if arms[s] is not None:
                out["readings"].setdefault(reading, {})["s%d" % s] = pair(served_s[reading], arms[s][reading], ids, clean)
        if all(arms[s] is not None for s in SEEDS):
            out["pooled"][reading] = pool(served_s[reading], arms[42][reading], served_s[reading], arms[7][reading],
                                          ids, clean)
            one = out["readings"][reading]
            out["verdict"][reading] = K.call(out["pooled"][reading]["untouched"], one["s42"]["untouched"],
                                             one["s7"]["untouched"])


def test_readings(rep):
    """Test v2, reporting only: each seed against the served 4B and, once re-measured on this stack, against the
    SFT start and GRPO run 1. Returns the test ids and the comparators' rows, for the chain's own steps."""
    test = C.load_jsonl(str(REPO / "data" / "splits" / "test.jsonl"))
    ids = [c["id"] for c in test]
    served = exec_file(SERVED_TEST)
    refs = {name: exec_file(ref_folder(name) + "/exec_test.jsonl") for name, _ in TEST_REFS}
    out = rep["test"]
    out["n"] = len(ids)
    if served is not None:
        out["served_pct"] = C.pct(sum(served["match"][i] for i in ids), len(ids))
    for name, r in refs.items():
        if r is not None:
            out[name + "_pct"] = C.pct(sum(r["match"][i] for i in ids), len(ids))
    arms = {s: exec_file(arm_folder(s) + "/exec_test.jsonl") for s in SEEDS}
    for s in SEEDS:
        a = arms[s]
        if a is None:
            continue
        out["s%d" % s] = {"pct": C.pct(sum(a["match"][i] for i in ids), len(ids)),
                          "valid_pct": C.pct(sum(a["valid"][i] for i in ids), len(ids)),
                          "vs_served": (C.compare(served["match"], a["match"], ids, seed=BOOT_SEED)
                                        if served is not None else None)}
        for name, r in refs.items():
            out["s%d" % s]["vs_" + name] = C.compare(r["match"], a["match"], ids, seed=BOOT_SEED) if r else None
    if all(arms[s] is not None for s in SEEDS):
        for name, base in [("served", served)] + list(refs.items()):
            if base is not None:
                out["pooled_vs_" + name] = F.pooled(base["match"], arms[42]["match"], base["match"], arms[7]["match"],
                                                    ids, seed=BOOT_SEED)
    return ids, dict(refs, served=served)


def chain_steps(val_rows, test_rows, ids, clean, test_ids):
    """The served chain's own steps on this stack (descriptive, one run each): later stage minus earlier."""
    out = []
    for base, arm, what in CHAIN_STEPS:
        row = {"base": base, "arm": arm, "what": what}
        b, a = val_rows.get(base), val_rows.get(arm)
        if b is not None and a is not None:
            row["untouched"] = C.compare(b["match"], a["match"], clean, seed=BOOT_SEED)
            row["all"] = C.compare(b["match"], a["match"], ids, seed=BOOT_SEED)
        tb, ta = test_rows.get(base), test_rows.get(arm)
        if tb is not None and ta is not None:
            row["test"] = C.compare(tb["match"], ta["match"], test_ids, seed=BOOT_SEED)
        out.append(row)
    return out


def both_rows(v, t, clean, test_ids):
    """The untouched val rows and the test v2 rows as one held-out set, keyed apart."""
    out = {"v:" + i: v["match"][i] for i in clean}
    out.update({"t:" + i: t["match"][i] for i in test_ids})
    return out


def four_recipes(val_rows, test_rows, clean, test_ids):
    """The four recipes side by side (post hoc, descriptive; asked for 2026-11-24): each recipe's greedy share on the
    untouched val rows, on test v2, and on both together, and each pair on both together. val_rows and test_rows map
    a recipe to its exec rows, and "gated" to {seed: rows}. The gated recipe's share is the mean of its two seeds,
    and its pairs pool them as the pre-registered readings do."""
    both_ids = ["v:" + i for i in clean] + ["t:" + i for i in test_ids]
    runs = {}
    for k, _ in RECIPES:
        v, t = val_rows.get(k), test_rows.get(k)
        if k == "gated":
            if v and t and all(v.get(s) is not None and t.get(s) is not None for s in SEEDS):
                runs[k] = {s: (v[s]["match"], t[s]["match"], both_rows(v[s], t[s], clean, test_ids)) for s in SEEDS}
        elif v is not None and t is not None:
            runs[k] = {None: (v["match"], t["match"], both_rows(v, t, clean, test_ids))}
    out = {"n_untouched": len(clean), "n_test": len(test_ids), "n_both": len(both_ids), "recipes": {}, "pairs": []}
    for k, what in RECIPES:
        if k not in runs:
            continue
        r = {"what": what}
        for j, (key, ids) in enumerate((("untouched", clean), ("test", test_ids), ("both", both_ids))):
            right = {s: sum(x[j][i] for i in ids) for s, x in runs[k].items()}
            r[key + "_pct"] = C.pct(sum(right.values()), len(right) * len(ids))
            if len(right) > 1:
                r[key + "_seeds"] = {"s%d" % s: C.pct(n, len(ids)) for s, n in right.items()}
        out["recipes"][k] = r
    for base, arm, what in RECIPE_PAIRS:
        if base not in runs or arm not in runs:
            continue
        b = runs[base][None][2]
        row = {"base": base, "arm": arm, "what": what}
        if arm == "gated":
            a = {s: runs[arm][s][2] for s in SEEDS}
            row["seeds"] = {"s%d" % s: C.compare(b, a[s], both_ids, seed=BOOT_SEED) for s in SEEDS}
            row["both"] = F.pooled(b, a[SEEDS[0]], b, a[SEEDS[1]], both_ids, seed=BOOT_SEED)
            row["verdict"] = K.call(row["both"], *(row["seeds"]["s%d" % s] for s in SEEDS))
        else:
            row["both"] = C.compare(b, runs[arm][None][2], both_ids, seed=BOOT_SEED)
        out["pairs"].append(row)
    return out


def build():
    val = C.load_jsonl(str(C.VAL))
    ids = [c["id"] for c in val]
    cases = {c["id"]: c for c in val}
    tier = {c["id"]: c["tier"] for c in val}
    clean = C.untouched_ids(val)
    subset = [i for i in ids if i not in set(clean)]
    rep = {"n": len(ids), "n_untouched": len(clean), "arms": {}, "stack_check": None, "readings": {}, "pooled": {},
           "verdict": {k: None for k, _ in GREEDY}, "e_control": None, "test": {},
           "sampled": {"arms": {}, "readings": {}, "pooled": {}, "verdict": {k: None for k, _ in SAMPLED}},
           "rounds": {}, "chain": {}, "fuel": None, "notes": []}
    served = R.exec_rows(SERVED)
    ref = {k: R.exec_rows(ref_folder(k)) for k in ("sft", "grpo1", "served")}
    gated = {s: R.exec_rows(arm_folder(s)) for s in SEEDS}
    ctrl = {s: R.exec_rows(control_folder(s)) for s in SEEDS}
    listed = [("served 4B (recorded)", served), ("SFT start (today's stack)", ref["sft"]),
              ("GRPO run 1 (today's stack)", ref["grpo1"]), ("served 4B (re-measured)", ref["served"])]
    listed += [("gated from SFT, seed %d" % s, gated[s]) for s in SEEDS]
    listed += [("ungated from SFT, seed %d" % s, ctrl[s]) for s in SEEDS]
    for label, a in listed:
        if a is not None:
            rep["arms"][label] = describe(a, ids, clean, tier)
    if served is not None and ref["served"] is not None:
        same = sum(served["match"][i] == ref["served"]["match"][i] for i in ids)
        rep["stack_check"] = {"same_verdicts": same, "n": len(ids),
                              "remeasured_vs_recorded": C.compare(served["match"], ref["served"]["match"], ids,
                                                                  seed=BOOT_SEED)}
        if same < STACK_AGREEMENT * len(ids):
            rep["notes"].append("the served adapter re-measured gives the recorded verdict on %d of %d val rows, under "
                                "%.0f%%: the stack may have changed, and that is looked at before any reading is used"
                                % (same, len(ids), 100 * STACK_AGREEMENT))
    if any((REPO / control_folder(s)).exists() for s in SEEDS):
        rep["e_control"] = "the ungated control rounds"
    e_base = {s: ctrl[s] for s in SEEDS} if rep["e_control"] else None
    bases = {"S": {s: served for s in SEEDS}, "G": {s: ref["sft"] for s in SEEDS}, "E": e_base,
             "E1": {s: ref["grpo1"] for s in SEEDS}}
    greedy_readings(rep, gated, bases, ids, clean)
    sampled_readings(rep, gated, served, ids, clean, cases)
    test_ids, test_rows = test_readings(rep)
    rep["chain_steps"] = chain_steps({"sft": ref["sft"], "grpo1": ref["grpo1"], "served": served}, test_rows, ids,
                                     clean, test_ids)
    gated_test = {s: exec_file(arm_folder(s) + "/exec_test.jsonl") for s in SEEDS}
    rep["four_recipes"] = four_recipes({"sft": ref["sft"], "grpo1": ref["grpo1"], "served": served, "gated": gated},
                                       dict(test_rows, gated=gated_test), clean, test_ids)
    sft_subset = sum(ref["sft"]["match"][i] for i in subset) if ref["sft"] is not None else None
    rep["sft_subset_rows"] = sft_subset
    for kind, folder_of in (("gated", arm_folder), ("ungated", control_folder)):
        for s in SEEDS:
            facts = round_facts(folder_of(s))
            if facts is None:
                continue
            rep["rounds"]["%s-s%d" % (kind, s)] = facts
            if sft_subset is not None and facts["step0_rows"] is not None \
                    and abs(facts["step0_rows"] - sft_subset) > STEP0_TOLERANCE_ROWS:
                rep["notes"].append("%s at seed %d: step 0 reads %d of %d rows, the SFT start's greedy pass %d; a gap "
                                    "above %d rows is looked at before the arm's result is used" % (
                                        kind, s, facts["step0_rows"], SUBSET_ROWS, sft_subset, STEP0_TOLERANCE_ROWS))
    for name, (folder, _) in CHAIN.items():
        rep["chain"][name] = round_facts(folder)
    if (RUN / "fuel.json").exists():
        rep["fuel"] = json.loads((RUN / "fuel.json").read_text(encoding="utf-8"))
    return rep


# ------------------------------------------------------------ the report

def pooled_text(p):
    return "%+.1f [%+.1f, %+.1f]" % (p["diff_pts"], p["ci95"][0], p["ci95"][1])


def pair_rows(L, names, readings, pooled):
    for name, what in names:
        for s, r in readings.get(name, {}).items():
            L.append("| %s, seed %s | %s | %s |" % (what, s[1:], R.fmt(r["untouched"]), R.fmt(r["all"])))
        if name in pooled:
            L.append("| %s, two seeds pooled (bootstrap) | %s | %s |" % (
                what, pooled_text(pooled[name]["untouched"]), pooled_text(pooled[name]["all"])))


def window_text(w, key, scale=100.0, digits=0):
    if not w or not w.get(key) or None in w[key]:
        return "—"
    a, b = w[key]
    return ("%.*f → %.*f" % (digits, scale * a, digits, scale * b))


def shelves_text(shelves):
    if not shelves:
        return "—"
    names = ("cliff", "frontier", "known")
    total = sum(shelves.get(k, 0) for k in names)
    return " / ".join("%.0f%%" % (100 * shelves.get(k, 0) / total) for k in names) if total else "—"


def render(rep):
    L = ["# Gated GRPO from the SFT adapter against the served chain (val)", "",
         "By the rules fixed before the run; built by `scripts/grpo_sft_gated/report.py`. Primary rows: the "
         "%d never used for choosing; all %d are secondary." % (rep["n_untouched"], rep["n"]), "",
         "| arm | untouched val | full val | valid | tokens | T1 / T2 / T3 |", "|---|---|---|---|---|---|"]
    for k, a in rep["arms"].items():
        L.append("| %s | **%s%%** | %s%% | %s%% | %s | %s |" % (
            k, a["untouched_pct"], a["full_pct"], a["valid_pct"], a["tokens"] if a["tokens"] is not None else "—",
            " / ".join("%s%%" % a["tiers"][t] for t in TIERS)))
    if rep["stack_check"]:
        sc = rep["stack_check"]
        L += ["", "Stack check: the served adapter re-measured today gives the recorded verdict on %d of %d val rows "
              "(%s)." % (sc["same_verdicts"], sc["n"], R.fmt(sc["remeasured_vs_recorded"]))]
    L += ["", "## Greedy readings (exact McNemar, paired bootstrap 95% interval)", "",
          "| reading | untouched (primary rows) | all val |", "|---|---|---|"]
    pair_rows(L, GREEDY, rep["readings"], rep["pooled"])
    for name, what in GREEDY:
        v = rep["verdict"].get(name)
        if v is None:
            continue
        if name == "E1":
            L += ["", "**E1: %s** (descriptive: its control is one run, trained on the pre-2026-09-16 kernels and "
                  "train file)." % v]
        else:
            L += ["", "**%s, by the pre-registered rule: %s.** %s" % (what.split(" (")[0], v, meaning(name, v))]
    t = rep["test"]
    if any(k.startswith("s") and k[1:].isdigit() for k in t):
        refs = [(name, what) for name, what in TEST_REFS if name + "_pct" in t]
        also = "".join(", %s %s%%" % (what, t[name + "_pct"]) for name, what in refs)
        L += ["", "## Test v2, reporting only (%d rows; the served 4B reads %s%%%s)" % (
                  t["n"], t.get("served_pct"), also), ""]
        if refs:
            L += ["All on this stack. The SFT start and GRPO run 1 were re-measured on test v2 on 2026-11-24, after the "
                  "run, on request; no verdict is read from test v2.", ""]
        L += ["| arm | test v2 | valid | against the served 4B |" + "".join(" against %s |" % w for _, w in refs),
              "|---|---|---|---|" + "---|" * len(refs)]
        for s in SEEDS:
            x = t.get("s%d" % s)
            if x:
                L.append("| gated from SFT, seed %d | **%s%%** | %s%% | %s |" % (
                    s, x["pct"], x["valid_pct"], R.fmt(x["vs_served"]) if x["vs_served"] else "—")
                    + "".join(" %s |" % (R.fmt(x["vs_" + n]) if x.get("vs_" + n) else "—") for n, _ in refs))
        if "pooled_vs_served" in t:
            L.append("| two seeds pooled (bootstrap) | | | %s |" % pooled_text(t["pooled_vs_served"])
                     + "".join(" %s |" % (pooled_text(t["pooled_vs_" + n]) if "pooled_vs_" + n in t else "—")
                               for n, _ in refs))
    steps = [r for r in rep.get("chain_steps", []) if "untouched" in r or "test" in r]
    if steps:
        L += ["", "## The served chain's own steps (descriptive; one run each, this stack)", "",
              "| step | untouched val | all val | test v2 |", "|---|---|---|---|"]
        for r in steps:
            L.append("| %s | %s | %s | %s |" % (r["what"], *(R.fmt(r[k]) if k in r else "—"
                                                              for k in ("untouched", "all", "test"))))
    fr = rep.get("four_recipes")
    if fr and fr["recipes"]:
        L += ["", "## The four recipes side by side (post hoc, descriptive; added 2026-11-24)", "",
              "Greedy, this stack. \"Both\" is the %d untouched val rows and the %d test v2 rows together (%d); the "
              "pre-registered readings above use the val rows alone. The gated recipe is the mean of its two seeds "
              "(seed %d / seed %d in brackets), and its pairs pool them." % (
                  fr["n_untouched"], fr["n_test"], fr["n_both"], *SEEDS), "",
              "| recipe | untouched val | test v2 | both |", "|---|---|---|---|"]
        for r in fr["recipes"].values():
            cells = []
            for key in ("untouched", "test", "both"):
                seeds = r.get(key + "_seeds")
                cells.append("%s%%" % r[key + "_pct"]
                             + (" (%s)" % " / ".join(str(seeds["s%d" % s]) for s in SEEDS) if seeds else ""))
            L.append("| %s | %s |" % (r["what"], " | ".join(cells)))
        if fr["pairs"]:
            L += ["", "| pair, on both | difference |" + "".join(" seed %d |" % s for s in SEEDS) + " reading |",
                  "|---|---|" + "---|" * len(SEEDS) + "---|"]
            for p in fr["pairs"]:
                if "seeds" in p:
                    L.append("| %s | %s |" % (p["what"], pooled_text(p["both"]))
                             + "".join(" %+.1f |" % p["seeds"]["s%d" % s]["diff_pts"] for s in SEEDS)
                             + " %s, by the OPD rule (post hoc) |" % p["verdict"])
                else:
                    L.append("| %s | %s |" % (p["what"], R.fmt(p["both"])) + " |" * len(SEEDS) + " one run each |")
    sm = rep["sampled"]
    if sm["arms"]:
        L += ["", "## Sampled readings (secondary): 8 samples per val row at T 1, the 4B verifier at lambda 0", "",
              "| arm (untouched rows) | pick | any of 8 | share right | distinct | rule answers right / wrong / asks |",
              "|---|---|---|---|---|---|"]
        for k, a in sm["arms"].items():
            u = a["untouched"]
            L.append("| %s | **%s%%** | %s%% | %s%% | %s | %s%% / %s%% / %s%% |" % (
                k, u["pick_pct"], u["any8_pct"], u["share_right_pct"], u["distinct"],
                u.get("answers_right_pct"), u.get("answers_wrong_pct"), u.get("asks_pct")))
        if sm["readings"]:
            L += ["", "| reading, against the served 4B's samples | untouched (primary rows) | all val |", "|---|---|---|"]
            pair_rows(L, SAMPLED, sm["readings"], sm["pooled"])
            for name, what in SAMPLED:
                if sm["verdict"].get(name):
                    L += ["", "**%s: %s** (secondary)." % (what[0].upper() + what[1:], sm["verdict"][name])]
    L += ["", "## The rounds (descriptive)", "",
          "Mixed = groups whose 8 samples disagree on correctness, the only groups with a real gradient; first → last "
          "100 steps.", "",
          "| round | best step (subset) | step 0 rows (SFT start's pass) | cliff / frontier / known: start, chosen, end "
          "| mixed groups | zero-signal groups | entropy | train hours (last attempt) | resumed at |",
          "|---|---|---|---|---|---|---|---|---|"]
    rounds = [(k, v) for k, v in rep["rounds"].items()]
    rounds += [("chain: " + CHAIN[k][1], v) for k, v in rep["chain"].items() if v]
    for k, x in rounds:
        w = x.get("training")
        L.append("| %s | %s (%s%%) | %s (%s) | %s; %s; %s | %s | %s | %s | %s | %s |" % (
            k, x["best_step"], x["best_subset_pct"], x["step0_rows"],
            rep["sft_subset_rows"] if not k.startswith("chain") else "—",
            shelves_text(x.get("shelves_start")), shelves_text(x.get("shelves_chosen")), shelves_text(x.get("shelves_end")),
            window_text(w, "mixed"), window_text(w, "reward_state/zero_signal_groups"),
            window_text(w, "entropy", scale=1.0, digits=2), x.get("train_hours", "—"),
            ", ".join(map(str, x["resumed_at"])) or "—"))
    if rep["fuel"]:
        f = rep["fuel"]
        L += ["", "The SFT start's probe: fuel %s (floor %s), mean p %s%%, cliff / frontier / known %s." % (
            f["fuel"], f["floor"], f["mean_p_pct"],
            " / ".join("%s%%" % f["shelves_pct"][k] for k in ("cliff", "frontier", "known")))]
    if rep["notes"]:
        L += ["", "## Notes", ""] + ["- " + n for n in rep["notes"]]
    return "\n".join(L) + "\n"


def main():
    rep = build()
    (RUN / "sft_gated.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    text = render(rep)
    (RUN / "sft_gated.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
