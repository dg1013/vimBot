#!/usr/bin/env python3
"""Two difficulty-gated epochs straight from the SFT adapter, against the served chain at its own budget, by
its pre-registered rules. CPU only: reads the files the driver writes, writes
sft_gated_2ep.md and sft_gated_2ep.json in the run folder, and works on partial results (a verdict
waits for both seeds).

Each arm continues a 2026-11-23 round (one gated epoch from the SFT adapter) from its step 818 to step 1,636.
Greedy readings on the 295 val rows never used for choosing (primary), all 545, and the 724 of the untouched val
rows and test v2 together:

    S2   against the served 4B (SFT -> GRPO run 1 -> one gated round)        primary: decides
    H    against the same seed's one-epoch chosen adapter                     secondary
    G2   against the SFT adapter                                              sanity
    E1'  against GRPO run 1                                                   descriptive

Also: the verifier's pick and a right answer among 8 samples against the served 4B's samples (secondary), test v2
against every comparator (reporting only), the wiring checks, and each epoch's training-side readings.

    python scripts/grpo_sft_gated_2ep/report.py
    python scripts/grpo_sft_gated_2ep/report.py --check FOLDER --source SRC --end-step N   # the wiring, one folder
"""
import argparse
import hashlib
import importlib.util
import json
import pathlib
import re
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = load("grpo_sft_gated_report", REPO / "scripts" / "grpo_sft_gated" / "report.py")   # the 2026-11-23 run's
C, F, K, R, D = G.C, G.F, G.K, G.R, G.D        # compare(), pooled(), call() (the OPD rule), exec_rows(), sampled()
RUN = REPO / "runs" / "grpo_sft_gated_2ep_2026-11-24"
SEEDS = (42, 7)
BOOT_SEED = 20261124
RESUME_STEP = 818            # one epoch: 6,548 train prompts // 8 per step
END_STEP = 2 * RESUME_STEP   # the served chain's budget
WINDOW = 100                 # steps at each end of an epoch, for the training-side readings
STACK_AGREEMENT = 0.97
SETS = ("untouched", "all", "both", "test")    # "both": the untouched val rows and test v2 together
GREEDY = (("S2", "S2: two gated epochs vs the served 4B (primary)"),
          ("H", "H: two gated epochs vs the same seed's one epoch (secondary)"),
          ("G2", "G2: two gated epochs vs the SFT adapter (sanity)"),
          ("E1p", "E1′: two gated epochs vs GRPO run 1 (descriptive)"))
SAMPLED = G.SAMPLED          # the verifier's pick, and a right answer among the 8
MEANING = {
    "S2": {"helps": ("Gating the whole budget from the SFT adapter beats the served chain at the chain's own budget. "
                     "For an RL stage from an SFT start, gating from the first step becomes the recipe. The adapter "
                     "is a candidate to replace the served 4B; the swap is a separate decision."),
           "tied": ("At an equal budget, gating from the start is level with the chain at this resolution: the "
                    "chain's ungated first epoch bought nothing measurable over a gated one, so either order will "
                    "do. The served adapter stays: there is no measured gain to swap for."),
           "hurts": ("The chain beats gating from the start even at its own budget: its ungated first epoch did "
                     "something that gated epochs did not. The served adapter and the chain stay.")},
    "H": {"helps": "The second gated epoch raised held-out accuracy over the first.",
          "tied": "The second gated epoch added nothing measurable over the first.",
          "hurts": ("The second gated epoch cost held-out accuracy: the selection moved into it on the subset's "
                    "noise.")},
    "G2": {"helps": "The run learned from its start.",
           "tied": "The run did not move its start: it is looked at before anything else is concluded.",
           "hurts": "The run lost ground from its start: it is looked at before anything else is concluded."},
}
RESUME_LINE = re.compile(r"resuming from checkpoint-(\d+): (\d+) evaluation rows kept, "
                         r"best so far ([0-9.]+|n/a)% at step (\S+)")
OBS_LINE = re.compile(r"difficulty: (\d+) observations from this run's log")


def arm_folder(seed):
    return "runs/qwen3.5-4b-sft-gated-2ep-s%d" % seed


def one_epoch_folder(seed):
    return G.arm_folder(seed)


def meaning(reading, verdict):
    return MEANING.get(reading, {}).get(verdict)


# ------------------------------------------------------------ the wiring

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def newest_step(folder):
    """The global step of the newest complete checkpoint, or None."""
    steps = []
    for state in pathlib.Path(folder).glob("checkpoint-*/trainer_state.json"):
        try:
            steps.append(json.loads(state.read_text(encoding="utf-8"))["global_step"])
        except (ValueError, KeyError):
            continue
    return max(steps) if steps else None


def expected_resume(source, resume_step=RESUME_STEP):
    """What a resume of `source` at `resume_step` must report: its evaluations so far, their best (the first of the
    highest, the trainer's tie rule), and the groups its log holds up to that step (the resume moves later ones
    aside, difficulty.trim_log)."""
    src = REPO / source
    rows = [r for r in C.load_jsonl(str(src / "eval_history.jsonl")) if r["step"] <= resume_step]
    best = max(rows, key=lambda r: (r["exec_match_pct"], -r["step"]))
    with open(src / "difficulty_log.jsonl", encoding="utf-8") as fh:
        observations = sum(1 for line in fh
                           if line.strip() and int(json.loads(line).get("step") or 0) <= resume_step)
    return {"rows": len(rows), "best": best["exec_match_pct"], "best_step": best["step"], "observations": observations}


def check_continuation(folder, source, end_step=END_STEP, resume_step=RESUME_STEP):
    """The pre-registered wiring checks for one continued folder: the list of what fails ([] when all hold)."""
    d, src = REPO / folder, REPO / source
    fails = []
    seeded = d / "seeded_from.json"
    if not seeded.exists():
        fails.append("no seeded_from.json: the folder was not seeded by the driver")
    else:
        rec = json.loads(seeded.read_text(encoding="utf-8"))
        if rec.get("step") != resume_step:
            fails.append("seeded at step %s, not %d" % (rec.get("step"), resume_step))
        if rec.get("checkpoint_sha256") != sha256(src / "final" / "adapter_model.safetensors"):
            fails.append("the copied checkpoint-%d adapter is not the source's final/ adapter" % resume_step)
        if rec.get("best_sha256") != sha256(src / "best" / "adapter_model.safetensors"):
            fails.append("the copied best/ is not the source's best/")
    want = expected_resume(source, resume_step)
    log = (d / "train.log").read_text(encoding="utf-8", errors="replace") if (d / "train.log").exists() else ""
    resumed = [m for m in RESUME_LINE.finditer(log) if int(m.group(1)) == resume_step]
    if not resumed:
        fails.append("train.log has no resume from checkpoint-%d" % resume_step)
    else:
        m = resumed[0]
        if int(m.group(2)) != want["rows"]:
            fails.append("the resume kept %s evaluation rows, not the source's %d" % (m.group(2), want["rows"]))
        if m.group(3) == "n/a" or float(m.group(3)) != want["best"] or m.group(4) != str(want["best_step"]):
            fails.append("the resume's best so far is %s%% at step %s, not the source's %s%% at step %s"
                         % (m.group(3), m.group(4), want["best"], want["best_step"]))
    observed = OBS_LINE.search(log)
    if observed is None or int(observed.group(1)) != want["observations"]:
        fails.append("the book loaded %s observations from the run's log, not the source's %d"
                     % (observed.group(1) if observed else "no", want["observations"]))
    if newest_step(d) != end_step:
        fails.append("the newest checkpoint is at step %s, not %d" % (newest_step(d), end_step))
    if not (d / "grpo_val.json").exists():
        fails.append("no grpo_val.json: the run did not finish")
    return fails


# ------------------------------------------------------------ the readings

def adapter_rows(folder, test_path=None):
    """An adapter's greedy val rows (exec_rows) and test v2 rows, or None until its val rows exist."""
    val = R.exec_rows(folder)
    if val is None:
        return None
    return {"val": val, "test": G.exec_file(test_path) if test_path else None}


def views(a, clean, ids, test_ids):
    """One adapter's 0/1 rows per set; a set is missing when its rows are."""
    out = {"untouched": a["val"]["match"], "all": a["val"]["match"]}
    if a.get("test") is not None:
        out["both"] = G.both_rows(a["val"], a["test"], clean, test_ids)
        out["test"] = a["test"]["match"]
    return out


def set_ids(clean, ids, test_ids):
    return {"untouched": clean, "all": ids, "both": ["v:" + i for i in clean] + ["t:" + i for i in test_ids],
            "test": test_ids}


def pair(base, arm, rows_of):
    """Arm minus base on every set both have: exact McNemar and the paired bootstrap."""
    return {k: C.compare(base[k], arm[k], rows_of[k], seed=BOOT_SEED) for k in SETS if k in base and k in arm}


def pool(b42, a42, b7, a7, rows_of):
    """The two seeds pooled: each row's mean of its two paired differences, with the bootstrap interval."""
    keys = [k for k in SETS if all(k in x for x in (b42, a42, b7, a7))]
    return {k: F.pooled(b42[k], a42[k], b7[k], a7[k], rows_of[k], seed=BOOT_SEED) for k in keys}


def greedy_readings(rep, arms, bases, rows_of):
    """arms: {seed: views}; bases: {reading: {seed: views}}. Verdicts by the OPD rule on each set but test v2."""
    for name, base in bases.items():
        for s in SEEDS:
            if arms.get(s) is not None and base.get(s) is not None:
                rep["readings"].setdefault(name, {})["s%d" % s] = pair(base[s], arms[s], rows_of)
        if all(arms.get(s) is not None and base.get(s) is not None for s in SEEDS):
            rep["pooled"][name] = pool(base[42], arms[42], base[7], arms[7], rows_of)
            one = rep["readings"][name]
            rep["verdict"][name] = {k: K.call(rep["pooled"][name][k], one["s42"][k], one["s7"][k])
                                    for k in ("untouched", "all", "both") if k in rep["pooled"][name]}


def sampled_readings(rep, arms_val, served_val, ids, clean, cases):
    out = rep["sampled"]
    agree_dir = RUN / "agree"
    served_s = D.sampled(D.SERVED, ids)
    if served_s is not None:
        out["arms"]["served"] = D.describe(served_s, D.agreement("served", D.SERVED["samples"], served_s["probe"],
                                                                 cases, cache_dir=agree_dir), served_val, ids, clean)
    got = {}
    for s in SEEDS:
        name = "gated-2ep-s%d" % s
        paths = D.sample_paths(name, RUN)
        got[s] = D.sampled(paths, ids) if arms_val.get(s) is not None else None
        if got[s] is None:
            continue
        if got[s]["k_mismatch"]:
            rep["notes"].append("%s: on %d rows the examples and the samples disagree on whether any sample is right"
                                % (name, got[s]["k_mismatch"]))
        out["arms"][name] = D.describe(got[s], D.agreement(name, paths["samples"], got[s]["probe"], cases,
                                                           cache_dir=agree_dir), arms_val[s], ids, clean)
    if served_s is None:
        return
    rows_of = {"untouched": clean, "all": ids}
    for reading, _ in SAMPLED:
        base = {"untouched": served_s[reading], "all": served_s[reading]}
        for s in SEEDS:
            if got[s] is not None:
                arm = {"untouched": got[s][reading], "all": got[s][reading]}
                out["readings"].setdefault(reading, {})["s%d" % s] = pair(base, arm, rows_of)
        if all(got[s] is not None for s in SEEDS):
            a42 = {"untouched": got[42][reading], "all": got[42][reading]}
            a7 = {"untouched": got[7][reading], "all": got[7][reading]}
            out["pooled"][reading] = pool(base, a42, base, a7, rows_of)
            one = out["readings"][reading]
            out["verdict"][reading] = K.call(out["pooled"][reading]["untouched"], one["s42"]["untouched"],
                                             one["s7"]["untouched"])


def epoch_windows(folder):
    """Mixed groups, groups with no gradient, and entropy over the first and last WINDOW steps of each epoch, from
    the newest checkpoint's log (which carries the first epoch's rows, since the resume loaded them)."""
    states = sorted((REPO / folder).glob("checkpoint-*/trainer_state.json"),
                    key=lambda p: int(p.parent.name.split("-")[-1]))
    if not states:
        return None
    rows = [r for r in json.loads(states[-1].read_text(encoding="utf-8"))["log_history"] if "step" in r]
    spans = {"epoch 1": (1, RESUME_STEP), "epoch 2": (RESUME_STEP + 1, END_STEP)}
    out = {}
    for label, (lo, hi) in spans.items():
        for end, (a, b) in (("first", (lo, lo + WINDOW - 1)), ("last", (hi - WINDOW + 1, hi))):
            sel = [r for r in rows if a <= r["step"] <= b]
            if not sel:
                continue
            mean = (lambda key: round(statistics.fmean([r[key] for r in sel if key in r]), 3)
                    if any(key in r for r in sel) else None)
            am, nm = mean("reward_state/all_match_groups"), mean("reward_state/no_match_groups")
            out["%s, %s %d" % (label, end, WINDOW)] = {
                "mixed": round(1 - am - nm, 3) if am is not None and nm is not None else None,
                "zero_signal": mean("reward_state/zero_signal_groups"), "entropy": mean("entropy")}
    return out


def arm_facts(folder, source):
    d = REPO / folder
    hist = d / "eval_history.jsonl"
    if not hist.exists():
        return None
    evals = C.load_jsonl(str(hist))
    best = max(evals, key=lambda e: (e["exec_match_pct"], -e["step"]))
    out = {"best_step": best["step"], "best_subset_pct": best["exec_match_pct"], "finished": (d / "grpo_val.json").exists(),
           "curve": [[e["step"], e["exec_match_pct"]] for e in evals], "newest_step": newest_step(d)}
    if out["finished"]:
        tr = json.loads((d / "grpo_val.json").read_text(encoding="utf-8"))["training"]
        out["best_step"], out["best_subset_pct"] = tr["best_step"], tr["best_subset_exec_match_pct"]
        out["train_hours"] = round(tr["train_seconds"] / 3600, 2)
    out["second_epoch"] = out["best_step"] > RESUME_STEP
    for name, path in (("shelves_at_818", REPO / source / "gate_history.json"), ("shelves_end", d / "gate_history.json")):
        if path.exists():
            out[name] = json.loads(path.read_text(encoding="utf-8")).get("final_shelves")
    out["resumed_at"] = sorted(int(f.stem.split("-")[-1]) for f in d.glob("train_config.resume-*.json"))
    out["windows"] = epoch_windows(folder)
    out["wiring"] = check_continuation(folder, source) if out["finished"] else None
    return out


def build():
    val = C.load_jsonl(str(C.VAL))
    ids = [c["id"] for c in val]
    cases = {c["id"]: c for c in val}
    tier = {c["id"]: c["tier"] for c in val}
    clean = C.untouched_ids(val)
    test = C.load_jsonl(str(REPO / "data" / "splits" / "test.jsonl"))
    test_ids = [c["id"] for c in test]
    rows_of = set_ids(clean, ids, test_ids)
    rep = {"n": len(ids), "n_untouched": len(clean), "n_test": len(test_ids), "n_both": len(rows_of["both"]),
           "arms": {}, "stack_check": None, "readings": {}, "pooled": {}, "verdict": {k: None for k, _ in GREEDY},
           "sampled": {"arms": {}, "readings": {}, "pooled": {}, "verdict": {k: None for k, _ in SAMPLED}},
           "facts": {}, "check": None, "notes": []}
    served = adapter_rows(G.SERVED, G.SERVED_TEST)
    sft = adapter_rows(G.ref_folder("sft"), G.ref_folder("sft") + "/exec_test.jsonl")
    grpo1 = adapter_rows(G.ref_folder("grpo1"), G.ref_folder("grpo1") + "/exec_test.jsonl")
    one = {s: adapter_rows(one_epoch_folder(s), one_epoch_folder(s) + "/exec_test.jsonl") for s in SEEDS}
    two = {s: adapter_rows(arm_folder(s), arm_folder(s) + "/exec_test.jsonl") for s in SEEDS}
    restack = R.exec_rows(str((RUN / "stack" / "served").relative_to(REPO)))
    listed = [("served 4B (recorded)", served), ("SFT adapter (2026-11-23 ref)", sft),
              ("GRPO run 1 (2026-11-23 ref)", grpo1)]
    listed += [("one gated epoch, seed %d" % s, one[s]) for s in SEEDS]
    listed += [("two gated epochs, seed %d" % s, two[s]) for s in SEEDS]
    for label, a in listed:
        if a is not None:
            rep["arms"][label] = G.describe(a["val"], ids, clean, tier)
            if a.get("test") is not None:
                rep["arms"][label]["test_pct"] = C.pct(sum(a["test"]["match"][i] for i in test_ids), len(test_ids))
    if restack is not None and served is not None:
        rep["arms"]["served 4B (re-measured, this run)"] = G.describe(restack, ids, clean, tier)
        same = sum(served["val"]["match"][i] == restack["match"][i] for i in ids)
        rep["stack_check"] = {"same_verdicts": same, "n": len(ids), "holds": same >= STACK_AGREEMENT * len(ids)}
        if not rep["stack_check"]["holds"]:
            rep["notes"].append("the served adapter re-measured gives the recorded verdict on %d of %d val rows, under "
                                "%.0f%%: the stack may have changed, and that is looked at before any reading is used"
                                % (same, len(ids), 100 * STACK_AGREEMENT))
    v = {s: views(two[s], clean, ids, test_ids) if two[s] is not None else None for s in SEEDS}
    bases = {"S2": {s: served for s in SEEDS}, "H": dict(one), "G2": {s: sft for s in SEEDS},
             "E1p": {s: grpo1 for s in SEEDS}}
    bases = {k: {s: views(b, clean, ids, test_ids) if b is not None else None for s, b in by.items()}
             for k, by in bases.items()}
    greedy_readings(rep, v, bases, rows_of)
    sampled_readings(rep, {s: two[s]["val"] if two[s] else None for s in SEEDS},
                     served["val"] if served else None, ids, clean, cases)
    for s in SEEDS:
        facts = arm_facts(arm_folder(s), one_epoch_folder(s))
        if facts is not None:
            rep["facts"]["s%d" % s] = facts
            if facts["wiring"]:
                rep["notes"].append("seed %d: a wiring check failed (%s); looked at before the arm's result is used"
                                    % (s, "; ".join(facts["wiring"])))
    check = RUN / "check"
    if (check / "train.log").exists():
        rep["check"] = {"passed": (check / "check.ok").exists()}
    return rep


# ------------------------------------------------------------ the report

def pooled_text(p):
    return "%+.1f [%+.1f, %+.1f]" % (p["diff_pts"], p["ci95"][0], p["ci95"][1])


def reading_rows(L, names, readings, pooled, keys):
    for name, what in names:
        for s, r in readings.get(name, {}).items():
            L.append("| %s, seed %s | %s |" % (what, s[1:], " | ".join(R.fmt(r[k]) if k in r else "—" for k in keys)))
        if name in pooled:
            L.append("| %s, two seeds pooled (bootstrap) | %s |" % (
                what, " | ".join(pooled_text(pooled[name][k]) if k in pooled[name] else "—" for k in keys)))


def render(rep):
    L = ["# Two gated epochs from the SFT adapter against the served chain at its own budget", "",
         "By the rules fixed before the run; built by `scripts/grpo_sft_gated_2ep/report.py`. Primary rows: the "
         "%d val rows never used for choosing. Secondary: all %d, and the %d of the untouched val rows and test v2 "
         "together. Only S2 on the primary rows decides anything." % (rep["n_untouched"], rep["n"], rep["n_both"]), "",
         "| adapter | untouched val | full val | valid | tokens | T1 / T2 / T3 | test v2 |", "|---|---|---|---|---|---|---|"]
    for k, a in rep["arms"].items():
        L.append("| %s | **%s%%** | %s%% | %s%% | %s | %s | %s |" % (
            k, a["untouched_pct"], a["full_pct"], a["valid_pct"], a["tokens"] if a["tokens"] is not None else "—",
            " / ".join("%s%%" % a["tiers"][t] for t in G.TIERS), "%s%%" % a["test_pct"] if "test_pct" in a else "—"))
    if rep["stack_check"]:
        sc = rep["stack_check"]
        L += ["", "Stack check: the served adapter re-measured gives the recorded verdict on %d of %d val rows (%s)."
              % (sc["same_verdicts"], sc["n"], "holds" if sc["holds"] else "FAILS")]
    if rep["check"]:
        L += ["", "The continuation check: %s." % ("passed" if rep["check"]["passed"] else "not passed")]
    L += ["", "## Greedy readings (exact McNemar per seed, paired bootstrap 95% interval)", "",
          "| reading | untouched (primary rows) | all val | untouched val + test v2 | test v2 (reporting only) |",
          "|---|---|---|---|---|"]
    reading_rows(L, GREEDY, rep["readings"], rep["pooled"], SETS)
    for name, what in GREEDY:
        v = rep["verdict"].get(name)
        if not v:
            continue
        others = ", ".join("%s %s" % ({"all": "all val", "both": "val + test v2"}[k], v[k]) for k in ("all", "both")
                           if k in v)
        if name == "E1p":
            L += ["", "**E1′: %s** on the primary rows (descriptive; %s)." % (v["untouched"], others)]
        else:
            L += ["", "**%s, by the pre-registered rule: %s.** %s (Secondary sets: %s.)" % (
                what.split(" (")[0], v["untouched"], meaning(name, v["untouched"]) or "", others)]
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
            L += ["", "| reading, against the served 4B's samples | untouched (primary rows) | all val |",
                  "|---|---|---|"]
            reading_rows(L, SAMPLED, sm["readings"], sm["pooled"], ("untouched", "all"))
            for name, what in SAMPLED:
                if sm["verdict"].get(name):
                    L += ["", "**%s: %s** (secondary)." % (what[0].upper() + what[1:], sm["verdict"][name])]
    if rep["facts"]:
        L += ["", "## The continuations (descriptive)", "",
              "| seed | chosen step (subset) | in the second epoch | newest checkpoint | train hours | wiring |",
              "|---|---|---|---|---|---|"]
        for s, f in rep["facts"].items():
            L.append("| %s | %s (%s%%) | %s | %s | %s | %s |" % (
                s[1:], f["best_step"], f["best_subset_pct"], "yes" if f["second_epoch"] else "no", f["newest_step"],
                f.get("train_hours", "—"), "—" if f["wiring"] is None else ("holds" if not f["wiring"] else "FAILS")))
        L += ["", "| seed | window | mixed groups | no-gradient groups | entropy |", "|---|---|---|---|---|"]
        for s, f in rep["facts"].items():
            for label, w in (f["windows"] or {}).items():
                L.append("| %s | %s | %s | %s | %s |" % (s[1:], label, w["mixed"], w["zero_signal"], w["entropy"]))
        L += ["", "Selection curves (step: subset %), both epochs:", ""]
        for s, f in rep["facts"].items():
            L.append("- seed %s: %s" % (s[1:], " ".join("%d:%s" % (st, v) for st, v in f["curve"])))
    if rep["notes"]:
        L += ["", "## Notes", ""] + ["- " + n for n in rep["notes"]]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", help="check one continued folder's wiring and exit 0 if it holds")
    ap.add_argument("--source", help="with --check: the round the folder continues")
    ap.add_argument("--end-step", type=int, default=END_STEP, help="with --check: the step the run must reach")
    args = ap.parse_args(argv)
    if args.check:
        if not args.source:
            ap.error("--check needs --source")
        fails = check_continuation(args.check, args.source, end_step=args.end_step)
        for f in fails:
            print("[wiring] FAILS: " + f)
        print("[wiring] %s: %s" % (args.check, "holds" if not fails else "%d check(s) failed" % len(fails)))
        return 0 if not fails else 1
    rep = build()
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "sft_gated_2ep.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    text = render(rep)
    (RUN / "sft_gated_2ep.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
