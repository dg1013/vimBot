#!/usr/bin/env python3
"""The right-answer discount against the 2026-11-04 rounds, by
its pre-registered rules. Three readings, each the
discounted round against the control round from the same start and seed, the
two seeds pooled by the OPD rule:

    pick     the confirmed verifier's choice among 8 samples   (primary)
    any8     a right answer anywhere among the 8 samples       (secondary)
    greedy   the single answer of each round's chosen adapter  (guard)

and the descriptive readings. Reads the files the driver writes, writes
discount.md and discount.json in the run folder, and works on
partial results (a verdict waits for both seeds). No GPU. The sandbox runs
each sampled command once, for the table of how the 8 samples agree; those
runs are measurement only and are cached under agree/.

    python scripts/grpo_discount/report.py
"""
import importlib.util
import json
import pathlib
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = load("opd27b_report", REPO / "scripts" / "opd27b" / "report.py")     # exec_rows(), arm_rows(), fmt()
K, F, C = R.K, R.F, R.C            # call(): the conjunction rule; pooled(); compare(), untouched_ids(), pct()
V = load("reranker_verifier_lib", REPO / "scripts" / "reranker" / "verifier_lib.py")   # group(), rule_outcomes()
P = load("readings_protocol", REPO / "scripts" / "readings" / "readings_protocol.py")  # reading_status(), norm_key()
sys.path.insert(0, str(REPO / "src"))
from evaluate import score                                             # noqa: E402

RUN = REPO / "runs" / "grpo_discount_2026-11-11"
SEEDS = (42, 7)
BOOT_SEED = 20261111
LAMBDA = 0.0            # the verifier's frequency prior, fixed at 0 on 2026-10-16
ASK_AT = 5              # the deployed rule asks when the top result holds at most 5 of the 8 samples
SUBSET_ROWS = 250
STEP0_TOLERANCE_ROWS = 2
READINGS = (("pick", "the verifier's pick among 8 samples (primary)"),
            ("any8", "a right answer among the 8 samples"),
            ("greedy", "the chosen adapter's single answer (guard)"))
SERVED = {"samples": REPO / "runs" / "sample_rule_2026-10-09" / "probe_val.jsonl",
          "examples": REPO / "runs" / "reranker_2026-10-16" / "val_examples.jsonl",
          "scores": REPO / "runs" / "reranker_2026-10-16" / "verifier-4b" / "val_scores_step818.jsonl"}
WINDOW = 100            # training-side readings: the first and the last 100 steps


def control_folder(seed):
    return "runs/qwen3.5-4b-opd27b-grpo-s%d" % seed


def arm_folder(seed):
    return "runs/qwen3.5-4b-opd27b-grpo-disc-s%d" % seed


def sample_paths(name, run=None):
    run = RUN if run is None else pathlib.Path(run)
    return {k: run / k / (name + ".jsonl") for k in ("samples", "examples", "scores")}


# ------------------------------------------------------------ the 8 samples

def sampled(paths, ids):
    """What an adapter's 8 samples per row say, or None until its samples,
    examples and scores are complete. Per row: the label of the verifier's
    pick among the samples, whether any sample is right, the share right."""
    if not all(pathlib.Path(p).exists() for p in paths.values()):
        return None
    probe = {r["id"]: r for r in C.load_jsonl(str(paths["samples"]))}
    if any(i not in probe for i in ids):
        return None
    examples = [e for e in C.load_jsonl(str(paths["examples"])) if e["id"] in probe]
    scores = {(r["id"], r["cand_mode"], r["cand_command"]): r["score"] for r in C.load_jsonl(str(paths["scores"]))}
    if any((e["id"], e["cand_mode"], e["cand_command"]) not in scores for e in examples):
        return None
    outcome = V.rule_outcomes(V.group(examples), scores, lam=LAMBDA)
    pick, any8 = {}, {}
    for i in ids:
        o = outcome.get(i) or {}
        pick[i] = int(bool(o.get("verifier_samples")))     # no rankable sample: no answer, so wrong
        any8[i] = int(bool(o.get("oracle_samples")))
    return {"pick": pick, "any8": any8, "probe": probe,
            "share": {i: probe[i]["k"] / probe[i]["G"] for i in ids},
            "distinct": {i: len(probe[i].get("commands") or []) for i in ids},
            "k_mismatch": sum(any8[i] != int(probe[i]["k"] > 0) for i in ids)}


def view(case, probe_row, entries):
    """How one row's samples agree, by executed result: scripts/readings/
    sample_rule.py's `sample_view` (the deployed rule's reading), plus whether
    the most common result is the wanted buffer. `entries[i]` is the
    executor's entry for probe_row["commands"][i], or None."""
    cmds = probe_row.get("commands") or []
    n = sum(c.get("n", 1) for c in cmds)
    masses = {}
    for c, e in zip(cmds, entries):
        status = P.reading_status(case, e) if c.get("command") is not None else "unrun"
        if status == "ok":
            key = P.norm_key(e["buffer_after"])
            masses[key] = masses.get(key, 0) + c.get("n", 1)
    if not masses or not n:
        return {"top_share": 0.0, "top_right": False, "asks": True}
    top_key = max(masses, key=lambda k: (masses[k], k == P.norm_key(case["buffer_after"])))
    share = masses[top_key] / n
    return {"top_share": share, "top_right": top_key == P.norm_key(case["buffer_after"]),
            "asks": share * 8 <= ASK_AT + 1e-9}


def execute(case, mode, command, timeout=5.0):
    entry = None
    for _ in range(2):                      # the trainer's one retry on a timeout
        entry = score([case], {case["id"]: {"command": command, "mode": mode}},
                      timeout=timeout)["per_case"][case["id"]]
        if not entry["timeout"]:
            break
    return entry


def agreement(name, samples_path, probe, cases, workers=8, cache_dir=None):
    """{id: view} for an adapter's samples, cached against the samples file."""
    cache_dir = RUN / "agree" if cache_dir is None else pathlib.Path(cache_dir)
    cache = cache_dir / (name + ".json")
    stat = pathlib.Path(samples_path).stat()
    sig = [stat.st_size, stat.st_mtime_ns]
    if cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved.get("sig") == sig:
            return saved["rows"]
    jobs = [(i, n) for i, row in probe.items() if i in cases
            for n, c in enumerate(row.get("commands") or []) if c.get("command") is not None]

    def run(job):
        i, n = job
        c = probe[i]["commands"][n]
        return job, execute(cases[i], c["mode"], c["command"])

    done = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for job, entry in pool.map(run, jobs):
            done[job] = entry
    rows = {i: view(cases[i], row, [done.get((i, n)) for n in range(len(row.get("commands") or []))])
            for i, row in probe.items() if i in cases}
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"sig": sig, "rows": rows}) + "\n", encoding="utf-8")
    return rows


def describe(arm, agree, greedy, ids, clean):
    out = {}
    for key, rows in (("untouched", clean), ("all", ids)):
        d = {"pick_pct": C.pct(sum(arm["pick"][i] for i in rows), len(rows)),
             "any8_pct": C.pct(sum(arm["any8"][i] for i in rows), len(rows)),
             "share_right_pct": round(100 * statistics.fmean(arm["share"][i] for i in rows), 1),
             "distinct": round(statistics.fmean(arm["distinct"][i] for i in rows), 2)}
        if agree is not None:
            d["answers_right_pct"] = C.pct(sum(1 for i in rows if not agree[i]["asks"] and agree[i]["top_right"]), len(rows))
            d["answers_wrong_pct"] = C.pct(sum(1 for i in rows if not agree[i]["asks"] and not agree[i]["top_right"]), len(rows))
            d["asks_pct"] = C.pct(sum(1 for i in rows if agree[i]["asks"]), len(rows))
        if greedy is not None:
            d["greedy_pct"] = C.pct(sum(greedy["match"][i] for i in rows), len(rows))
        out[key] = d
    return out


# ------------------------------------------------------------ the rounds

def history_window(folder, keys):
    """Means of logged training metrics over the first and the last WINDOW
    steps, from the newest checkpoint's trainer_state.json."""
    states = sorted((REPO / folder).glob("checkpoint-*/trainer_state.json"),
                    key=lambda p: int(p.parent.name.split("-")[-1]))
    if not states:
        return None
    rows = [r for r in json.loads(states[-1].read_text(encoding="utf-8"))["log_history"] if "step" in r]
    if not rows:
        return None
    last = max(r["step"] for r in rows)
    out = {"last_step": last}
    for key in keys:
        first = [r[key] for r in rows if key in r and r["step"] <= WINDOW]
        end = [r[key] for r in rows if key in r and r["step"] > last - WINDOW]
        out[key] = [round(statistics.fmean(first), 3) if first else None,
                    round(statistics.fmean(end), 3) if end else None]
    return out


def round_facts(folder, reward_key):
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
    out["resumed_at"] = sorted(int(f.stem.split("-")[-1]) for f in d.glob("train_config.resume-*.json"))
    out["training"] = history_window(folder, (reward_key, "reward_state/match", "reward_state/all_match_groups",
                                              "reward_state/zero_signal_groups", "reward_state/distinct_commands",
                                              "reward_state/keys_share", "entropy"))
    return out


# ------------------------------------------------------------ the report

def meaning(v):
    """What the verdicts mean, as decided before the run."""
    if v.get("pick") is None:
        return None
    if v["pick"] == "helps":
        text = ("The discount gives a sampled system more than the standard reward does from the same start. The next "
                "step is a separate decision: the discount on the served chain, with a test v2 row only after that.")
    elif v.get("any8") == "helps":
        text = ("The discount widened what the 8 samples hold, but the verifier did not turn that into better picks: "
                "for the pick, the verifier is the limit, not the reward. Nothing served changes.")
    else:
        text = ("Shaping the reward at the group level moves the sampled systems no more than it moved the single "
                "answer. The reward is not the lever on these prompts: no more RL rounds run on the 4B on these "
                "prompts, as decided on 2026-11-04, and nothing served changes.")
    if v.get("greedy") == "hurts":
        text += " The discounted round's single answer is worse than the standard round's; that is the discount's price."
    return text


def build():
    val = C.load_jsonl(str(C.VAL))
    ids = [c["id"] for c in val]
    cases = {c["id"]: c for c in val}
    clean = C.untouched_ids(val)
    rep = {"n": len(ids), "n_untouched": len(clean), "arms": {}, "readings": {}, "pooled": {},
           "verdict": {k: None for k, _ in READINGS}, "against_start": {}, "rounds": {}, "notes": []}
    arms, greedy = {}, {}
    names = [(s, kind, "%s-s%d" % (kind, s)) for s in SEEDS for kind in ("start", "ctrl", "disc")]
    for s, kind, name in names:
        paths = sample_paths(name)
        arms[name] = sampled(paths, ids)
        greedy[name] = {"start": lambda: R.arm_rows(s)[0], "ctrl": lambda: R.exec_rows(control_folder(s)),
                        "disc": lambda: R.exec_rows(arm_folder(s))}[kind]()
        if arms[name] is None:
            continue
        if arms[name]["k_mismatch"]:
            rep["notes"].append("%s: on %d rows the examples and the samples disagree on whether any sample is "
                                "right" % (name, arms[name]["k_mismatch"]))
        agree = agreement(name, paths["samples"], arms[name]["probe"], cases)
        rep["arms"][name] = describe(arms[name], agree, greedy[name], ids, clean)
    served = sampled(SERVED, ids)
    if served is not None:
        rep["arms"]["served"] = describe(served, agreement("served", SERVED["samples"], served["probe"], cases),
                                         R.exec_rows("runs/qwen3.5-4b-grpo-gated-leg2"), ids, clean)

    def values(kind, s, reading):
        name = "%s-s%d" % (kind, s)
        if reading == "greedy":
            return greedy[name]["match"] if greedy[name] is not None else None
        return arms[name][reading] if arms[name] is not None else None

    for reading, _ in READINGS:
        for s in SEEDS:
            a, b = values("ctrl", s, reading), values("disc", s, reading)
            if a is None or b is None:
                continue
            rep["readings"].setdefault(reading, {})["s%d" % s] = {
                key: C.compare(a, b, rows, seed=BOOT_SEED) for rows, key in ((clean, "untouched"), (ids, "all"))}
        if all("s%d" % s in rep["readings"].get(reading, {}) for s in SEEDS):
            rep["pooled"][reading] = {
                key: F.pooled(values("ctrl", 42, reading), values("disc", 42, reading),
                              values("ctrl", 7, reading), values("disc", 7, reading), rows, seed=BOOT_SEED)
                for rows, key in ((clean, "untouched"), (ids, "all"))}
            one = rep["readings"][reading]
            rep["verdict"][reading] = K.call(rep["pooled"][reading]["untouched"], one["s42"]["untouched"],
                                             one["s7"]["untouched"])
    for reading in ("pick", "any8"):                 # descriptive: each round against no RL at all
        for kind in ("ctrl", "disc"):
            got = {}
            for s in SEEDS:
                a, b = values("start", s, reading), values(kind, s, reading)
                if a is not None and b is not None:
                    got["s%d" % s] = C.compare(a, b, clean, seed=BOOT_SEED)
            if len(got) == len(SEEDS):
                got["pooled"] = F.pooled(values("start", 42, reading), values(kind, 42, reading),
                                         values("start", 7, reading), values(kind, 7, reading), clean, seed=BOOT_SEED)
            if got:
                rep["against_start"]["%s, %s" % (reading, kind)] = got
    for s in SEEDS:
        ctrl = round_facts(control_folder(s), "reward")
        disc = round_facts(arm_folder(s), "reward_state/undiscounted_reward")
        rep["rounds"]["s%d" % s] = {"ctrl": ctrl, "disc": disc}
        if ctrl and disc and None not in (ctrl["step0_rows"], disc["step0_rows"]):
            gap = abs(ctrl["step0_rows"] - disc["step0_rows"])
            if gap > STEP0_TOLERANCE_ROWS:
                rep["notes"].append("seed %d: step 0 reads %d of %d rows, the control's read %d; a gap above %d rows "
                                    "is looked at before the arm's result is used" % (
                                        s, disc["step0_rows"], SUBSET_ROWS, ctrl["step0_rows"], STEP0_TOLERANCE_ROWS))
    return rep


def pooled_text(p):
    return "%+.1f [%+.1f, %+.1f]" % (p["diff_pts"], p["ci95"][0], p["ci95"][1])


def render(rep):
    L = ["# GRPO with the right-answer discount, against the 2026-11-04 rounds (val)", "",
         "By the rules fixed before the run; built by `scripts/grpo_discount/report.py`. Primary rows: the %d "
         "never used for choosing; all %d are secondary. One draw of 8 samples per row at T 1; the pick is the "
         "verifier confirmed on 2026-10-16, with no frequency prior." % (rep["n_untouched"], rep["n"]), ""]
    if not rep["arms"]:
        L += ["Nothing sampled yet.", ""]
    else:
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
        L += ["", "`start` is OPD's adapter before any round, `ctrl` the 2026-11-04 round's final adapter, `disc` the "
              "discounted round's final adapter, `served` the deployed 4B on its own 2026-10 samples. The single "
              "answer is the greedy one: for `ctrl` and `disc`, of the adapter each round chose by its own rule. "
              "The rule columns read the deployed sample rule on the same 8 samples: it answers when one result "
              "holds 6 or more of them.", ""]
    L += ["## Readings: the discounted round against the control round (exact McNemar, paired bootstrap 95% interval)",
          "", "| reading | untouched (primary rows) | all val |", "|---|---|---|"]
    for reading, what in READINGS:
        for s in SEEDS:
            r = rep["readings"].get(reading, {}).get("s%d" % s)
            if r:
                L.append("| %s, seed %d | %s | %s |" % (what, s, R.fmt(r["untouched"]), R.fmt(r["all"])))
        if reading in rep["pooled"]:
            L.append("| %s, two seeds pooled | **%s** | %s |" % (
                what, pooled_text(rep["pooled"][reading]["untouched"]), pooled_text(rep["pooled"][reading]["all"])))
    v = rep["verdict"]
    if v["pick"]:
        L += ["", "**By the pre-registered rule: the pick %s, any of 8 %s, the single answer %s.** %s" % (
            v["pick"], v["any8"], v["greedy"], meaning(v))]
    else:
        L += ["", "No verdict yet: it waits for both seeds."]
    if rep["against_start"]:
        L += ["", "## Each round against no RL at all (descriptive, untouched rows)", "",
              "| reading | seed 42 | seed 7 | pooled |", "|---|---|---|---|"]
        label = {"ctrl": "the control round", "disc": "the discounted round"}
        for key, got in rep["against_start"].items():
            reading, kind = key.split(", ")
            L.append("| %s: %s against its start | %s | %s | %s |" % (
                dict(READINGS)[reading].split(" (")[0], label[kind],
                R.fmt(got["s42"]) if "s42" in got else "—", R.fmt(got["s7"]) if "s7" in got else "—",
                pooled_text(got["pooled"]) if "pooled" in got else "—"))
    L += ["", "## The rounds (descriptive)", "",
          "| seed | round | step 0 (of %d) | chosen step (subset) | last evaluation | sampled match, first → last %d steps "
          "| all-right groups | groups with no signal | distinct commands | entropy | cliff / frontier / known at the "
          "end | train hours | resumed at step |" % (SUBSET_ROWS, WINDOW), "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def pair(t, key, scale=100.0, unit="%"):
        if not t or t.get(key) is None or None in t[key]:
            return "—"
        return "%.1f%s → %.1f%s" % (scale * t[key][0], unit, scale * t[key][1], unit)

    for s in SEEDS:
        for kind, what in (("ctrl", "control"), ("disc", "discounted")):
            x = rep["rounds"]["s%d" % s][kind]
            if not x:
                L.append("| %d | %s | — | — | — | — | — | — | — | — | — | — | — |" % (s, what))
                continue
            t = x.get("training")
            shelves = "—"
            if "shelves_end" in x:
                total = sum(x["shelves_end"][k] for k in ("cliff", "frontier", "known"))
                shelves = " / ".join("%.1f%%" % (100 * x["shelves_end"][k] / total) for k in ("cliff", "frontier", "known"))
            L.append("| %d | %s | %s | %s (%s%%) | step %s, %s%% | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                s, what if x["finished"] else what + ", in progress", x["step0_rows"], x["best_step"],
                x["best_subset_pct"], x["last_eval"][0], x["last_eval"][1], pair(t, "reward_state/match"),
                pair(t, "reward_state/all_match_groups"), pair(t, "reward_state/zero_signal_groups"),
                pair(t, "reward_state/distinct_commands"),
                ("%.2f → %.2f" % tuple(t["entropy"])) if t and t.get("entropy") and None not in t["entropy"] else "—",
                shelves, x.get("train_hours", "—"),
                ", ".join(str(n) for n in x["resumed_at"]) if x.get("resumed_at") else "never"))
    if rep["notes"]:
        L += ["", "## Notes", ""] + ["- " + n for n in rep["notes"]]
    return "\n".join(L) + "\n"


def main():
    rep = build()
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "discount.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    text = render(rep)
    (RUN / "discount.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
