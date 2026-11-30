#!/usr/bin/env python3
"""The wrong-answer penalty against its base rounds, by
its pre-registered rules. The base is the one choose.py
recorded: the discounted rounds if the discount helped the samples, otherwise
the control rounds of 2026-11-04. Same starts, seeds, probes and trainer
defaults in both arms; the penalty is the only difference.

Three readings, each pooled over the two seeds by the OPD rule, as in the
discount run:

    pick     the confirmed verifier's choice among 8 samples   (primary)
    any8     a right answer anywhere among the 8 samples       (secondary)
    greedy   the single answer of each round's chosen adapter  (guard)

and one descriptive reading of what the penalty is aimed at: the share of rows
where one wrong result holds 6 or more of the 8 samples, so that the deployed
sample rule would answer, wrongly.

Reads the files the two drivers write, writes penalty.md and penalty.json
in the run folder, and works on partial results. No GPU; the sandbox
runs each sampled command once for the agreement columns (measurement only,
cached under agree/).

    python scripts/grpo_penalty/report.py
"""
import importlib.util
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D = load("grpo_discount_report", REPO / "scripts" / "grpo_discount" / "report.py")   # sampled(), agreement(), ...
CH = load("grpo_penalty_choose", HERE / "choose.py")                                 # BASES
R, K, F, C = D.R, D.K, D.F, D.C
RUN = REPO / "runs" / "grpo_penalty_2026-11-11"
SEEDS = (42, 7)
BOOT_SEED = 20261112
READINGS = D.READINGS
TARGET = "wrong"            # one wrong result holds 6+ of the 8 samples
PENALTY_KEYS = ("penalty/groups", "penalty/shift")
REWARD_KEY = {"ctrl": "reward", "disc": "reward_state/undiscounted_reward"}


def chosen(run=None):
    path = (RUN if run is None else pathlib.Path(run)) / "chosen.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def confident_wrong(agree, ids):
    """Per row: the deployed sample rule would answer (one result holds 6+ of 8) and that result is wrong."""
    return {i: int(not agree[i]["asks"] and not agree[i]["top_right"]) for i in ids}


PAUSED_LINE = re.compile(r"round s(\d+): paused with a checkpoint: .*\"train_seconds_this_attempt\": (\d+)")


def paused_seconds(seed, status_path=None):
    """Training seconds of a round's attempts that ended in a pause. The trainer's summary counts its
    last attempt only, and the pause marker is cleared when the next attempt starts, so the driver's
    status line is the one record of the earlier attempts."""
    path = pathlib.Path(status_path) if status_path else RUN / "status.txt"
    if not path.exists():
        return 0
    total = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        m = PAUSED_LINE.search(line)
        if m and int(m.group(1)) == seed:
            total += int(m.group(2))
    return total


def penalty_facts(folder):
    """What only a penalty round has: how often it penalized, how hard, how valid its answers stayed, an early stop."""
    d = REPO / folder
    out = {"penalty": D.history_window(folder, PENALTY_KEYS)}
    hist = d / "eval_history.jsonl"
    if hist.exists():
        evals = C.load_jsonl(str(hist))
        valid = [e["valid_pct"] for e in evals if "valid_pct" in e]
        if valid:
            out["valid_pct"] = {"start": valid[0], "lowest": min(valid), "last": valid[-1]}
    stop = d / "STOPPED_EARLY"
    out["stopped_early_at"] = json.loads(stop.read_text(encoding="utf-8"))["step"] if stop.exists() else None
    return out


def meaning(v, base):
    """What the verdicts mean, as decided before the run."""
    if v.get("pick") is None:
        return None
    where = "on top of the discount" if base == "disc" else "on the plain reward"
    if v["pick"] == "helps":
        text = ("Penalising groups with no right answer, %s, gives a sampled system more than its base rounds do. "
                "The next step is a separate decision: this recipe on the served chain, with a test v2 row only after "
                "that." % where)
    elif v.get("any8") == "helps":
        text = ("The penalty widened what the 8 samples hold, but the verifier did not turn that into better picks: "
                "for the pick, the verifier is the limit. Nothing served changes.")
    elif base == "disc":
        text = ("The penalty adds nothing to the discount for the sampled systems. The discount's own result stands, "
                "and nothing served changes.")
    else:
        text = ("Neither side of the reward, the discount on right answers or the penalty on wrong ones, moves the "
                "sampled systems. The reward is not the lever on these prompts: no more RL rounds run on the 4B on "
                "these prompts, and nothing served changes.")
    if v.get("greedy") == "hurts":
        text += " The penalty round's single answer is worse than its base round's; that is the penalty's price."
    return text


def build():
    val = C.load_jsonl(str(C.VAL))
    ids = [c["id"] for c in val]
    cases = {c["id"]: c for c in val}
    clean = C.untouched_ids(val)
    ch = chosen()
    rep = {"n": len(ids), "n_untouched": len(clean), "chosen": ch, "arms": {}, "readings": {}, "pooled": {},
           "verdict": {k: None for k, _ in READINGS}, "target": {}, "against": {}, "rounds": {}, "notes": []}
    arms, greedy, wrong = {}, {}, {}

    def add(name, paths, greedy_rows):
        arms[name], greedy[name] = D.sampled(paths, ids), greedy_rows
        if arms[name] is None:
            return
        agree = D.agreement(name, paths["samples"], arms[name]["probe"], cases, cache_dir=RUN / "agree")
        wrong[name] = confident_wrong(agree, ids)
        rep["arms"][name] = D.describe(arms[name], agree, greedy_rows, ids, clean)
        rep["arms"][name]["untouched"]["wrong_pct"] = rep["arms"][name]["untouched"].get("answers_wrong_pct")

    for s in SEEDS:
        add("start-s%d" % s, D.sample_paths("start-s%d" % s), R.arm_rows(s)[0])
        add("ctrl-s%d" % s, D.sample_paths("ctrl-s%d" % s), R.exec_rows(D.control_folder(s)))
        add("disc-s%d" % s, D.sample_paths("disc-s%d" % s), R.exec_rows(D.arm_folder(s)))
        if ch:
            name = "%s-s%d" % (ch["label"], s)
            add(name, D.sample_paths(name, run=RUN), R.exec_rows(CH.BASES[ch["base"]]["arm"] % s))
    if all(pathlib.Path(p).exists() for p in D.SERVED.values()):
        add("served", D.SERVED, R.exec_rows("runs/qwen3.5-4b-grpo-gated-leg2"))
    if ch is None:
        rep["notes"].append("No base is chosen yet: the choice is made when the discount run has finished.")
        return rep
    base, label = ch["base"], ch["label"]

    def values(kind, s, reading):
        name = "%s-s%d" % (kind, s)
        if reading == "greedy":
            return greedy[name]["match"] if greedy.get(name) is not None else None
        if reading == TARGET:
            return wrong.get(name)
        return arms[name][reading] if arms.get(name) is not None else None

    def paired(a_kind, b_kind, reading, rows_sets):
        got = {}
        for s in SEEDS:
            a, b = values(a_kind, s, reading), values(b_kind, s, reading)
            if a is not None and b is not None:
                got["s%d" % s] = {key: C.compare(a, b, rows, seed=BOOT_SEED) for rows, key in rows_sets}
        if len(got) == len(SEEDS):
            got["pooled"] = {key: F.pooled(values(a_kind, 42, reading), values(b_kind, 42, reading),
                                           values(a_kind, 7, reading), values(b_kind, 7, reading), rows, seed=BOOT_SEED)
                             for rows, key in rows_sets}
        return got

    both = ((clean, "untouched"), (ids, "all"))
    for reading, _ in READINGS:
        got = paired(base, label, reading, both)
        rep["readings"][reading] = {k: v for k, v in got.items() if k != "pooled"}
        if "pooled" in got:
            rep["pooled"][reading] = got["pooled"]
            rep["verdict"][reading] = K.call(got["pooled"]["untouched"], got["s42"]["untouched"], got["s7"]["untouched"])
    rep["target"] = paired(base, label, TARGET, both)
    others = [k for k in ("start", "ctrl", "disc") if k != base]
    for other in others:                              # descriptive: the penalty round against the other rounds
        for reading in ("pick", "any8"):
            got = paired(other, label, reading, ((clean, "untouched"),))
            if got:
                rep["against"]["%s, %s" % (reading, other)] = got
    for s in SEEDS:
        base_facts = D.round_facts(CH.BASES[base]["base_arm"] % s, REWARD_KEY[base])
        pen_facts = D.round_facts(CH.BASES[base]["arm"] % s, "reward_state/undiscounted_reward")
        if pen_facts:
            pen_facts.update(penalty_facts(CH.BASES[base]["arm"] % s))
            earlier = paused_seconds(s)
            if earlier and "train_hours" in pen_facts:
                pen_facts["train_hours"] = round(pen_facts["train_hours"] + earlier / 3600, 2)
        rep["rounds"]["s%d" % s] = {"base": base_facts, "pen": pen_facts}
        ctrl = D.round_facts(D.control_folder(s), "reward")
        if ctrl and pen_facts and None not in (ctrl["step0_rows"], pen_facts["step0_rows"]):
            gap = abs(ctrl["step0_rows"] - pen_facts["step0_rows"])
            if gap > D.STEP0_TOLERANCE_ROWS:
                rep["notes"].append("seed %d: step 0 reads %d of %d rows, the control's read %d; a gap above %d rows "
                                    "is looked at before the arm's result is used" % (
                                        s, pen_facts["step0_rows"], D.SUBSET_ROWS, ctrl["step0_rows"],
                                        D.STEP0_TOLERANCE_ROWS))
        if pen_facts and pen_facts.get("stopped_early_at") is not None:
            rep["notes"].append("seed %d: the round stopped itself at step %d: its single answer stayed %s points or "
                                "more below step 0. Its final adapter is the one at that step." % (
                                    s, pen_facts["stopped_early_at"], "8"))
    return rep


def render(rep):
    ch = rep["chosen"]
    L = ["# GRPO with the wrong-answer penalty (val)", "",
         "By the rules fixed before the run; built by `scripts/grpo_penalty/report.py`. Primary rows: the %d "
         "never used for choosing; all %d are secondary. One draw of 8 samples per row at T 1; the pick is the "
         "verifier confirmed on 2026-10-16, with no frequency prior." % (rep["n_untouched"], rep["n"]), ""]
    if ch:
        L += ["**The base: %s.** %s" % ({"ctrl": "the control rounds of 2026-11-04 (the plain reward)",
                                         "disc": "the discounted rounds"}[ch["base"]],
                                        ch["reason"][0].upper() + ch["reason"][1:] + "."), ""]
    if rep["arms"]:
        L += ["## The adapters, on the %d untouched rows" % rep["n_untouched"], "",
              "| adapter | pick among 8 | any of 8 right | single answer | samples right | rule answers, right "
              "| rule answers, wrong | rule asks | distinct commands |", "|---|---|---|---|---|---|---|---|---|"]
        for name, a in rep["arms"].items():
            u = a["untouched"]
            L.append("| `%s` | **%s%%** | %s%% | %s | %s%% | %s | %s | %s | %s |" % (
                name, u["pick_pct"], u["any8_pct"],
                ("%s%%" % u["greedy_pct"]) if "greedy_pct" in u else "—", u["share_right_pct"],
                ("%s%%" % u["answers_right_pct"]) if "answers_right_pct" in u else "—",
                ("%s%%" % u["answers_wrong_pct"]) if "answers_wrong_pct" in u else "—",
                ("%s%%" % u["asks_pct"]) if "asks_pct" in u else "—", u["distinct"]))
        L += ["", "`start` is OPD's adapter before any round, `ctrl` the 2026-11-04 round, `disc` the discounted "
              "round, `pen` the penalty round on the plain reward, `discpen` the penalty round on top of the discount, "
              "`served` the deployed 4B on its own 2026-10 samples. Sampled columns read each round's final adapter; "
              "the single answer is the greedy one of the adapter each round chose. The rule columns read the "
              "deployed sample rule on the same 8 samples: it answers when one result holds 6 or more of them.", ""]
    if ch:
        what = {"ctrl": "the control round", "disc": "the discounted round"}[ch["base"]]
        L += ["## Readings: the penalty round against %s (exact McNemar, paired bootstrap 95%% interval)" % what, "",
              "| reading | untouched (primary rows) | all val |", "|---|---|---|"]
        for reading, label in READINGS:
            for s in SEEDS:
                r = rep["readings"].get(reading, {}).get("s%d" % s)
                if r:
                    L.append("| %s, seed %d | %s | %s |" % (label, s, R.fmt(r["untouched"]), R.fmt(r["all"])))
            if reading in rep["pooled"]:
                L.append("| %s, two seeds pooled | **%s** | %s |" % (
                    label, D.pooled_text(rep["pooled"][reading]["untouched"]), D.pooled_text(rep["pooled"][reading]["all"])))
        v = rep["verdict"]
        if v["pick"]:
            L += ["", "**By the pre-registered rule: the pick %s, any of 8 %s, the single answer %s.** %s" % (
                v["pick"], v["any8"], v["greedy"], meaning(v, ch["base"]))]
        else:
            L += ["", "No verdict yet: it waits for both seeds."]
        if rep["target"]:
            L += ["", "## What the penalty is aimed at: rows where the samples agree on a wrong result (descriptive)", "",
                  "A negative number means fewer such rows than in %s." % what, "",
                  "| | untouched | all val |", "|---|---|---|"]
            for s in SEEDS:
                r = rep["target"].get("s%d" % s)
                if r:
                    L.append("| seed %d | %s | %s |" % (s, R.fmt(r["untouched"]), R.fmt(r["all"])))
            if "pooled" in rep["target"]:
                p = rep["target"]["pooled"]
                L.append("| two seeds pooled | **%s** | %s |" % (D.pooled_text(p["untouched"]), D.pooled_text(p["all"])))
        if rep["against"]:
            L += ["", "## The penalty round against the other rounds (descriptive, untouched rows)", "",
                  "| reading | seed 42 | seed 7 | pooled |", "|---|---|---|---|"]
            names = {"start": "its start (no RL at all)", "ctrl": "the control round", "disc": "the discounted round"}
            for key, got in rep["against"].items():
                reading, other = key.split(", ")
                L.append("| %s, against %s | %s | %s | %s |" % (
                    dict(READINGS)[reading].split(" (")[0], names[other],
                    R.fmt(got["s42"]["untouched"]) if "s42" in got else "—",
                    R.fmt(got["s7"]["untouched"]) if "s7" in got else "—",
                    D.pooled_text(got["pooled"]["untouched"]) if "pooled" in got else "—"))
        L += ["", "## The rounds (descriptive)", "",
              "| seed | round | step 0 (of %d) | chosen step (subset) | last evaluation | sampled match, first → last %d "
              "steps | groups with no signal | entropy | groups penalized | mean shift | valid answers: start / lowest "
              "/ last | stopped early | resumed at step | train hours, every attempt |" % (D.SUBSET_ROWS, D.WINDOW),
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

        def pair(t, key, scale=100.0, unit="%"):
            if not t or t.get(key) is None or None in t[key]:
                return "—"
            return "%.1f%s → %.1f%s" % (scale * t[key][0], unit, scale * t[key][1], unit)

        for s in SEEDS:
            for kind, label in (("base", "base"), ("pen", "penalty")):
                x = rep["rounds"].get("s%d" % s, {}).get(kind)
                if not x:
                    L.append("| %d | %s | — | — | — | — | — | — | — | — | — | — | — | — |" % (s, label))
                    continue
                t, p, vp = x.get("training"), x.get("penalty"), x.get("valid_pct")
                L.append("| %d | %s | %s | %s (%s%%) | step %s, %s%% | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    s, label if x["finished"] else label + ", in progress", x["step0_rows"], x["best_step"],
                    x["best_subset_pct"], x["last_eval"][0], x["last_eval"][1], pair(t, "reward_state/match"),
                    pair(t, "reward_state/zero_signal_groups"),
                    ("%.2f → %.2f" % tuple(t["entropy"])) if t and t.get("entropy") and None not in t["entropy"] else "—",
                    pair(p, "penalty/groups"), pair(p, "penalty/shift", scale=1.0, unit=""),
                    ("%s%% / %s%% / %s%%" % (vp["start"], vp["lowest"], vp["last"])) if vp else "—",
                    ("step %s" % x["stopped_early_at"]) if x.get("stopped_early_at") is not None else ("no" if kind == "pen" else "—"),
                    ", ".join(str(n) for n in x["resumed_at"]) if x.get("resumed_at") else "never",
                    x.get("train_hours", "—")))
    if rep["notes"]:
        L += ["", "## Notes", ""] + ["- " + n for n in rep["notes"]]
    return "\n".join(L) + "\n"


def main():
    rep = build()
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "penalty.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    text = render(rep)
    (RUN / "penalty.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
