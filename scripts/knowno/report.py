#!/usr/bin/env python3
"""KnowNo on vimBot: the report (CPU).

By its pre-registered rules, from what prep.py, mcqa.py and picker.py wrote. Everything is one
run: the first 8 served samples of each row. The cut-offs come from the 545 val rows and every reading is on the 429
test v2 rows. A score whose file is missing, or a menu the picker was never shown, is reported as missing: nothing is
estimated in its place.

One section is post hoc and says so: open_question.py's reading of the same sets with the open clarifying question in
place of the menu, added after the run.

    python scripts/knowno/report.py --run runs/knowno_2026-11-13      # -> report.md, report.json
"""
import argparse
import collections
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import knowno_lib as L                                            # noqa: E402
import open_question as OQ                                        # noqa: E402

FIXED = tuple("%d%%" % round(100 * lv) for lv in L.LEVELS)
MATCHED = (("asks~40%", "the deployed 5-of-8 rule"), ("asks~20%", "the verifier-gated ask"))
PICKED_SCORES = ("V", "M_served", "M_base")                       # the scores whose menus go to the picker
NAMES = {"V": "V, the verifier", "M_served": "M, the served 4B's letters", "M_base": "M, the base 4B's letters",
         "F": "F, the share of samples"}
CURVE = tuple(round(0.30 + 0.05 * i, 2) for i in range(14))       # 30% .. 95%
TIERS = ("T1", "T2", "T3")
BEHAVIOURS = (("main", "no command where the set is only \"none of these\"", lambda r: r),
              ("anyway", "answer anyway (secondary)", lambda r: r["anyway"]))
# What the report says about whose samples these are and which sections were fixed beforehand. The words are this
# run's; scripts/knowno27b rebinds them for the trained 27B, where the two last sections are pre-registered.
TEXT = {
    "student": "the served 4B",
    "matched": ("Each KnowNo row is at the level whose question rate on val is closest to 40% or to 20% (the deployed "
                "rule's and the verifier-gated ask's). Nothing: rows where no command is handed over.\n"),
    "earlier": ("The 2026-11-08 report gives the rule 58.6% and the verifier-gated ask 61.6% on test as means over "
                "20 draws of 8 samples."),
    "yes_only_title": "## No questions at all: answer only when the verifier says yes to its pick (post hoc)\n",
    "yes_only_intro": ("Not pre-registered: it is the bottom of the curve below, where every set is its top label "
                       "alone. The system gives its best-scored command when that outscores \"none of these\", and "
                       "nothing otherwise. No menu, no person, no cut-off to calibrate.\n"),
    "open_title": "## KnowNo's trigger with the open question in place of the menu (post hoc)\n",
    "open_intro": ("Not pre-registered. Added on 2026-11-14, after the run, to answer a question asked then: the run "
                   "only ever asked with a menu. The 2026-11-08 run put the open question to every row (the model's "
                   "question, the simulated user's reply in words, the model's command after it), so where a system "
                   "asks, the row comes to what that one dialogue came to. The rows of the deployed rule and of the "
                   "verifier-gated ask are built the same way. No model is called and nothing is executed.\n"),
}


def have_now(options):
    """What we have, on the same first 8 samples: {name: ({id: right}, {id: asked})}."""
    out = collections.OrderedDict()
    out["the single answer"] = ({i: o["base"]["direct"] for i, o in options.items()}, {i: 0 for i in options})
    out["the verifier's pick, no question"] = ({i: o["base"]["pick_one"] for i, o in options.items()},
                                               {i: 0 for i in options})
    out["the deployed 5-of-8 rule"] = ({i: o["base"]["rule_one"][0] for i, o in options.items()},
                                       {i: o["base"]["rule_one"][1] for i, o in options.items()})
    out["the verifier-gated ask"] = ({i: o["base"]["gate_one"][0] for i, o in options.items()},
                                     {i: o["base"]["gate_one"][1] for i, o in options.items()})
    return out


def share(values, ids):
    return L.pct(sum(values[i] for i in ids), len(ids))


def mean_or_none(xs):
    return round(sum(xs) / len(xs), 3) if xs else None


def letter_mass(run, score, keep):
    """For a letter score: the mean share of the model's next-token probability that sits on a row's letters, over
    the rows in `keep`. None for other scores, or when mcqa.py could not record it."""
    if not score.startswith("M_"):
        return None
    path = pathlib.Path(run) / ("mcqa_%s.jsonl" % score.split("_", 1)[1])
    got = [m for r in L.load_jsonl(path) if r["id"] in keep for m in (r.get("letter_mass") or []) if m is not None]
    return round(sum(got) / len(got), 3) if got else None


def picker_on_full(options, picks, ids, forced=None):
    """How the picker reads a row's full menu: by whether the right class is on it, by menu size, and by whether
    its reasoning ran into the thinking budget (`forced`: {(row id, menu key): bool}, where the picks file has it)."""
    rep = {"rows": len(ids), "no_option": 0, "not_picked": 0,
           "right_shown": collections.Counter(), "none_right": collections.Counter(), "by_size": {}, "by_budget": {}}
    right_total = 0
    for i in ids:
        opts = options[i]["k8"]
        if not opts:
            rep["no_option"] += 1
            continue
        pick = picks.get((i, L.menu_key(c["key"] for c in opts)))
        if pick is None:
            rep["not_picked"] += 1
            continue
        right = L.truth_keys(opts)
        size = "1" if len(opts) == 1 else "2" if len(opts) == 2 else "3+"
        ran_out = (forced or {}).get((i, L.menu_key(c["key"] for c in opts)))
        budget = None if ran_out is None else rep["by_budget"].setdefault(
            "ran into the budget" if ran_out else "finished within it",
            {"right_shown": 0, "right_taken": 0, "none_right": 0, "none_said": 0})
        if right:
            kind = "right" if pick in right else "none" if pick == L.NONE else "unparsed" if pick == "" else "wrong"
            rep["right_shown"][kind] += 1
            cell_ = rep["by_size"].setdefault(size, {"shown": 0, "right": 0})
            cell_["shown"] += 1
            cell_["right"] += kind == "right"
            right_total += kind == "right"
            if budget is not None:
                budget["right_shown"] += 1
                budget["right_taken"] += kind == "right"
        else:
            kind = "none" if pick == L.NONE else "unparsed" if pick == "" else "option"
            rep["none_right"][kind] += 1
            if budget is not None:
                budget["none_right"] += 1
                budget["none_said"] += kind == "none"
    rep["right_shown"], rep["none_right"] = dict(rep["right_shown"]), dict(rep["none_right"])
    rep["always_ask_right"] = L.pct(right_total, len(ids)) if not rep["not_picked"] else None
    return rep


def variant(options, ids, kind, cal):
    """V on another list of options or another calibration set: the three fixed levels, a perfect picker."""
    opts = {i: o[kind] for i, o in options.items()}
    probs = L.load_probs(None, options, "V", kind)
    out = collections.OrderedDict()
    for lv in L.LEVELS:
        q, rows = L.run_system(cal, ids["test"], opts, probs, round(1.0 - lv, 2))
        out["%d%%" % round(100 * lv)] = dict(L.summarize(rows), q=round(q, 4))
    out["ceiling"] = L.pct(sum(bool(L.truth_keys(opts[i])) for i in ids["test"]), len(ids["test"]))
    return out


def top_only(options, ids, kind):
    """Post hoc, not pre-registered: the bottom of the curve, where every set is its top label alone. The system
    asks nothing: it gives its best-scored option's command when that outscores "none of these" (the verifier says
    yes to its own pick), and nothing otherwise. Right, wrong and nothing, in percent of the test rows."""
    opts = {i: o[kind] for i, o in options.items()}
    probs = L.load_probs(None, options, "V", kind)
    got = [L.outcome(*L.decide(probs[i], 0.0)[:2], opts[i]) for i in ids["test"]]
    n = len(got)
    right, wrong = L.pct(sum(g["perfect"] for g in got), n), L.pct(sum(g["wrong_perfect"] for g in got), n)
    return {"right": right, "wrong": wrong, "nothing": L.pct(sum(no_command(g, "perfect", "wrong_perfect") for g in got), n)}


def no_command(v, right, wrong):
    """1 when a row ends with no command handed over: neither the right one nor a wrong one. Counted row by row,
    because three rounded shares need not sum to 100.0, so "what is left of 100" can be 0.1 off."""
    return 1 - v[right] - v[wrong]


def matched_entry(rows, test, rival_right, pick_only, get, tier_of=None):
    """One matched system under one behaviour: its rates, Q against the rival, and R when every menu was picked."""
    perfect = {i: get(rows[i])["perfect"] for i in test}
    entry = {"perfect_right": share(perfect, test),
             "perfect_wrong": share({i: get(rows[i])["wrong_perfect"] for i in test}, test),
             "perfect_nothing": share({i: no_command(get(rows[i]), "perfect", "wrong_perfect") for i in test}, test),
             "Q": L.compare(rival_right, perfect, test),
             "perfect_vs_pick_only": L.compare(pick_only, perfect, test)}
    missing = sum(get(rows[i])["picked"] is None for i in test)
    if missing:
        entry["not_picked"] = missing
        return entry
    picked = {i: get(rows[i])["picked"] for i in test}
    entry.update(picked_right=share(picked, test),
                 picked_wrong=share({i: get(rows[i])["wrong_picked"] for i in test}, test),
                 picked_nothing=share({i: no_command(get(rows[i]), "picked", "wrong_picked") for i in test}, test),
                 R_vs_perfect=L.compare(perfect, picked, test),
                 R_vs_rival=L.compare(rival_right, picked, test),
                 R_vs_pick_only=L.compare(pick_only, picked, test))
    if tier_of:
        entry["by_tier"] = {t: {"perfect": share(perfect, [i for i in test if tier_of[i] == t]),
                                "picked": share(picked, [i for i in test if tier_of[i] == t])} for t in TIERS}
    return entry


def build(run):
    options = L.load_options(run)
    ids = L.ids_by(options)
    cal, test = ids["val"], ids["test"]
    picks = L.load_picks(run)
    k8 = {i: o["k8"] for i, o in options.items()}
    tier_of = {i: o["tier"] for i, o in options.items()}
    have = have_now(options)
    rep = {"rows": {k: len(v) for k, v in ids.items()}, "picks_on_disk": len(picks), "missing_scores": [],
           "ceiling": {sp: L.pct(sum(bool(L.truth_keys(k8[i])) for i in ids[sp]), len(ids[sp])) for sp in ("val", "test")},
           "one_option_or_none": {sp: L.pct(sum(len(k8[i]) <= 1 for i in ids[sp]), len(ids[sp])) for sp in ("val", "test")},
           "have": collections.OrderedDict(
               (name, {"test": share(r, test), "val": share(r, cal), "asks_test": share(a, test),
                       "wrong_test": round(100.0 - share(r, test), 1),
                       "by_tier": {t: share(r, [i for i in test if tier_of[i] == t]) for t in TIERS}})
               for name, (r, a) in have.items()),
           "scores": collections.OrderedDict(), "readings": collections.OrderedDict(), "E": {}}

    systems = {}
    for score in L.SCORES:
        probs = L.load_probs(run, options, score)
        if probs is None:
            rep["missing_scores"].append(score)
            continue
        levels = L.system_levels(cal, k8, probs)
        srep = {"levels": collections.OrderedDict(), "guarantee": collections.OrderedDict(), "curve": []}
        for name, level in levels.items():
            q, rows = L.run_system(cal, ids["all"], k8, probs, round(1.0 - level, 2), picks)
            systems[(score, name)] = rows
            srep["levels"][name] = dict(L.summarize({i: rows[i] for i in test}), level=level, q=round(q, 4),
                                        val=L.summarize({i: rows[i] for i in cal}))
        for name, level in zip(FIXED, L.LEVELS):
            hits = sum(systems[(score, name)][i]["covered"] for i in test)
            ci = L.wilson(hits, len(test))
            # consistent: the pre-registered reading, the interval reaches the target. It does not show
            # coverage at the target or above; that needs the interval's lower end there (reaches).
            srep["guarantee"][name] = {"target": round(100 * level, 1), "coverage": L.pct(hits, len(test)), "ci95": ci,
                                       "consistent": ci[1] >= 100 * level, "reaches": ci[0] >= 100 * level,
                                       "resplit": L.resplit_coverage(ids["all"], k8, probs, round(1.0 - level, 2), len(cal))}
        for level in CURVE:
            _, rows = L.run_system(cal, test, k8, probs, round(1.0 - level, 2))
            s = L.summarize(rows)
            srep["curve"].append({"level": level, "coverage": s["coverage"], "asks": s["asks"], "abstains": s["abstains"],
                                  "right_perfect": s["right_perfect"], "wrong_perfect": s["wrong_perfect"],
                                  "anyway_right_perfect": s["anyway"]["right_perfect"],
                                  "anyway_wrong_perfect": s["anyway"]["wrong_perfect"]})
        truth = {i: (L.truth_keys(k8[i]) or [L.NONE])[0] for i in test}
        srep["ranking"] = {"top_is_truth": L.pct(sum(L.top_label(probs[i]) == truth[i] for i in test), len(test)),
                           "mean_p_truth": round(sum(probs[i][truth[i]] for i in test) / len(test), 3),
                           "mean_p_none_when_none": mean_or_none([probs[i][L.NONE] for i in test if truth[i] == L.NONE]),
                           "mean_p_none_when_right": mean_or_none([probs[i][L.NONE] for i in test if truth[i] != L.NONE]),
                           "letter_mass": letter_mass(run, score, set(test))}
        rep["scores"][score] = srep

    # E: the letter score's questions against the verifier's, at the same level
    for m in ("M_served", "M_base"):
        if m in rep["scores"] and "V" in rep["scores"]:
            rep["E"][m] = {name: L.compare({i: int(systems[("V", name)][i]["action"] == "ask") for i in test},
                                           {i: int(systems[(m, name)][i]["action"] == "ask") for i in test}, test)
                           for name in FIXED}

    # Q and R: the matched systems against what we have, under both behaviours
    pick_only = have["the verifier's pick, no question"][0]
    for score in PICKED_SCORES:
        if score not in rep["scores"]:
            continue
        out = collections.OrderedDict()
        for name, rival in MATCHED:
            rows = systems[(score, name)]
            lv = rep["scores"][score]["levels"][name]
            entry = {"level": lv["level"], "asks": lv["asks"], "abstains": lv["abstains"], "rival": rival,
                     "rival_right": share(have[rival][0], test), "rival_asks": share(have[rival][1], test)}
            for key, _, get in BEHAVIOURS:
                entry[key] = matched_entry(rows, test, have[rival][0], pick_only, get,
                                           tier_of if key == "main" else None)
            out[name] = entry
        rep["readings"][score] = out

    path = pathlib.Path(run) / "picks.jsonl"
    forced = {(r["id"], r["menu_key"]): bool(r["forced"]) for r in (L.load_jsonl(path) if path.exists() else [])
              if "forced" in r}
    rep["picker_full"] = {sp: picker_on_full(options, picks, ids[sp], forced) for sp in ("test", "val")}
    always = rep["picker_full"]["test"]["always_ask_right"]
    if always is not None:
        full_pick = {i: picks.get((i, L.menu_key(c["key"] for c in k8[i]))) if k8[i] else L.NONE for i in test}
        full = {i: int(full_pick[i] in L.truth_keys(k8[i])) for i in test}
        wrong = {i: int(full_pick[i] not in (L.NONE, "") and not full[i]) for i in test}
        rep["always_ask"] = {"picked_right": always, "picked_wrong": share(wrong, test),
                             "picked_nothing": share({i: 1 - full[i] - wrong[i] for i in test}, test),
                             "perfect_right": rep["ceiling"]["test"],
                             "vs": {name: L.compare(r, full, test) for name, (r, _) in have.items()}}
    rep["top_only"] = collections.OrderedDict((
        ("options by sandbox result (failed samples dropped)", top_only(options, ids, "k8")),
        ("options by command text (nothing executed)", top_only(options, ids, "t8"))))
    rep["descriptive"] = {"by command text": variant(options, ids, "t8", cal),
                          "the first 32 samples": variant(options, ids, "k32", cal),
                          "calibrated on the 295 untouched val rows": variant(options, ids, "k8", ids["untouched"])}
    asked = OQ.build(run, have, MATCHED, PICKED_SCORES)           # post hoc, added after the run
    if asked is not None:
        rep["open_question"] = asked
    return rep


# ------------------------------------------------------------ text

def signed(x):
    """+1.7, −0.7: a true minus sign, as the other reports print it."""
    return ("%+.1f" % x).replace("-", "−")


def cmp_text(c, words=("helps", "hurts", "tied")):
    verdict = {"helps": words[0], "hurts": words[1], "tied": words[2]}[c["verdict"]]
    p = "p < 0.001" if c["p"] < 0.001 else "p %.3f" % c["p"]
    return "%s [%s, %s], +%d / −%d, %s: **%s**" % (
        signed(c["diff_pts"]), signed(c["ci95"][0]), signed(c["ci95"][1]), c["gained"], c["lost"], p, verdict)


def cell(v, unit="%"):
    return "—" if v is None else "%s%s" % (v, unit)


def level_label(name, lv):
    return name if name in FIXED else "%s (level %d%%)" % (name.replace("asks~", "matched to "), round(100 * lv["level"]))


def side_by_side(rep):
    """Every system on one footing: (name, questions, right, wrong, nothing) in percent of the test rows. Nothing
    is rows where no command was handed over, counted (see no_command); the systems we have always give one."""
    rows = [(name, h["asks_test"], h["test"], h["wrong_test"], 0.0) for name, h in rep["have"].items()]
    for score, levels in rep["readings"].items():
        for name, e in levels.items():
            for key, _, _ in BEHAVIOURS:
                b = e[key]
                label = "KnowNo, %s, level %d%%%s" % (NAMES[score], round(100 * e["level"]),
                                                      "" if key == "main" else ", answer anyway")
                rows.append((label + ": perfect picker", e["asks"], b["perfect_right"], b["perfect_wrong"],
                             b["perfect_nothing"]))
                if "picked_right" in b:
                    rows.append((label + ": simulated picker", e["asks"], b["picked_right"], b["picked_wrong"],
                                 b["picked_nothing"]))
    if "always_ask" in rep:
        a = rep["always_ask"]
        rows.append(("every row's full menu: simulated picker", round(100.0 - rep["picker_full"]["test"]["no_option"]
                                                                       * 100.0 / rep["rows"]["test"], 1),
                     a["picked_right"], a["picked_wrong"], a["picked_nothing"]))
    return rows


def short_cmp(c):
    """A comparison for a table cell: +4.0 [+0.9, +7.2] helps."""
    return "%s [%s, %s] **%s**" % (signed(c["diff_pts"]), signed(c["ci95"][0]), signed(c["ci95"][1]), c["verdict"])


def render_open_question(q, rep):
    """The post-hoc section: the same sets with the open clarifying question in place of the menu (open_question.py)."""
    o = []
    o.append(TEXT["open_title"])
    o.append(TEXT["open_intro"])
    o.append("- Asked on every row, the open question is right on **%s%%** of test rows (%s%% of val).\n"
             "- The sets, levels and cut-offs are the ones above, and a lone surviving option is still given as the "
             "answer.\n"
             "- A set that is only \"none of these\" is read two ways: **nothing there** (no command, as "
             "pre-registered) and **asked there too** (a menu cannot help where no option is believed; a reply in "
             "words can).\n" % (q["every_row"]["test"]["right"], q["every_row"]["val"]["right"]))
    if q["no_dialogue"]["test"] or q["no_dialogue"]["val"]:
        o.append("%d test and %d val rows have no dialogue (the question came back empty); they are answered "
                 "directly and count as no question.\n" % (q["no_dialogue"]["test"], q["no_dialogue"]["val"]))
    for score, levels in q["systems"].items():
        o.append("### %s\n" % NAMES[score])
        o.append("| level | system | questions | right | wrong | nothing |\n|---|---|---|---|---|---|")
        for name, e in levels.items():
            label = "%d%% (matched to %s)" % (round(100 * e["level"]), e["rival"])
            m = rep["readings"].get(score, {}).get(name, {}).get("main")
            if m:
                o.append("| %s | menu, perfect picker | %s%% | %s%% | %s%% | %s%% |" % (
                    label, e["menu_asks"], m["perfect_right"], m["perfect_wrong"], m["perfect_nothing"]))
                if "picked_right" in m:
                    o.append("| %s | menu, simulated picker | %s%% | %s%% | %s%% | %s%% |" % (
                        label, e["menu_asks"], m["picked_right"], m["picked_wrong"], m["picked_nothing"]))
            for key, title in OQ.VARIANTS:
                v = e["variants"][key]
                o.append("| %s | open question, %s | %s%% | %s%% | %s%% | %s%% |" % (
                    label, title, v["asks"], v["right"], v["wrong"], v["nothing"]))
        o.append("")
        for name, e in levels.items():
            o.append("**Matched to %s** (level %d%%)\n" % (e["rival"], round(100 * e["level"])))
            for key, title in OQ.VARIANTS:
                v = e["variants"][key]
                o.append("- *Open question, %s:* %s%% right, %s%% wrong, questions on %s%%." % (
                    title, v["right"], v["wrong"], v["asks"]))
                o.append("  - against %s: %s" % (e["rival"], cmp_text(v["vs"][e["rival"]])))
                for other in v["vs"]:
                    if other != e["rival"] and other != "the single answer":
                        o.append("  - against %s: %s" % (other, cmp_text(v["vs"][other])))
                for who, c in v["vs_menu"].items():
                    o.append("  - against the same sets with the menu, %s picker: %s" % (
                        {"perfect": "perfect", "picked": "simulated"}[who], cmp_text(c)))
            o.append("")
    if "V" in q["systems"]:
        o.append("### Which rows the open question pays on (%s)\n" % NAMES["V"])
        o.append("The rows by what the set does with them. Right, in percent of the rows in each group; the "
                 "best-scored option and the verifier's pick are given with no question. The last column is the open "
                 "question against the best-scored option, paired over the group's rows: read the gaps from it, not "
                 "from the shares.\n")
        o.append("| level, rows | the set | rows | a right option is among the 8 | open question | best-scored option "
                 "| single answer | verifier's pick | menu, perfect picker | menu, simulated picker "
                 "| open question against best-scored option |\n|---|---|---|---|---|---|---|---|---|---|---|")
        for name, e in q["systems"]["V"].items():
            for sp in ("test", "val"):
                for action, title in OQ.ACTIONS:
                    a = e["by_action"][sp][action]
                    o.append("| %d%%, %s | %s | %d (%s%%) | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                        round(100 * e["level"]), sp, title, a["rows"], a["share"], cell(a["has_right"]),
                        cell(a["open_question"]), cell(a["best_option"]), cell(a["direct"]), cell(a["pick_only"]),
                        cell(a["menu_perfect"]), cell(a["menu_picked"]),
                        short_cmp(a["open_vs_best"]) if a["open_vs_best"] else "—"))
        o.append("")
    o.append("### No level at all: answer on the verifier's yes, otherwise ask the open question\n")
    o.append("The half that asks nothing is the table above (\"answer only on a yes\"); here its no-command rows "
             "get the open question. Val is split because the verifier's checkpoint was chosen on the choosing "
             "rows.\n")
    names = [n for n in rep["have"] if n != "the single answer"]
    o.append("| options | rows | questions | right | %s |\n|---|---|---|---|%s" % (
        " | ".join("against %s" % n for n in names), "---|" * len(names)))
    for kind, title in OQ.KINDS:
        for part, what in OQ.PARTS:
            y = q["yes_or_ask"][kind].get(part)
            if y:
                o.append("| %s | %s (%d) | %s%% | %s%% | %s |" % (
                    title, what, y["rows"], y["asks"], y["right"], " | ".join(short_cmp(y["vs"][n]) for n in names)))
    o.append("")
    for kind, title in OQ.KINDS:
        y = q["yes_or_ask"][kind].get("test")
        if y and y["asked_rows"]["rows"]:
            a = y["asked_rows"]
            o.append("- %s: on the %d test rows it asks about, the command after the reply is right on %s%%; the "
                     "single answer was right on %s%% of them and the verifier's pick on %s%%. Against the single answer "
                     "over all test rows: %s" % (title.capitalize(), a["rows"], a["open_question"], a["direct"],
                                                 a["pick_only"], cmp_text(y["vs"]["the single answer"])))
    o.append("")
    return o


def render(rep):
    o = []
    o.append("# KnowNo on vimBot: results\n")
    o.append("By its pre-registered rules. One run: the first 8 served samples of each row of %s. Cut-offs "
             "from the %d val rows; every number below is on the %d test v2 rows unless it says val.\n" % (
                 TEXT["student"], rep["rows"]["val"], rep["rows"]["test"]))
    if rep["missing_scores"]:
        o.append("**Not in this report yet:** %s (the score's file is missing or incomplete).\n" % "; ".join(
            NAMES[s] for s in rep["missing_scores"]))
    o.append("- The right command is among the first 8 samples on **%s%%** of test rows (%s%% of val). No menu of "
             "them can do better.\n- A row has one option or none on %s%% of test rows.\n" % (
                 rep["ceiling"]["test"], rep["ceiling"]["val"], rep["one_option_or_none"]["test"]))

    o.append("## Side by side\n")
    o.append(TEXT["matched"])
    o.append("| system | questions | right | wrong | nothing |\n|---|---|---|---|---|")
    for name, asks, right, wrong, nothing in side_by_side(rep):
        o.append("| %s | %s%% | %s%% | %s%% | %s%% |" % (name, asks, right, wrong, nothing))
    o.append("")

    o.append("## What we have now, on the same first 8 samples\n")
    o.append("| system | right | wrong command given | questions | right, val |\n|---|---|---|---|---|")
    for name, h in rep["have"].items():
        o.append("| %s | %s%% | %s%% | %s%% | %s%% |" % (name, h["test"], h["wrong_test"], h["asks_test"], h["val"]))
    o.append("\nOne run each. These systems always give a command, so wrong is 100%% minus right. %s\n"
             % TEXT["earlier"])

    o.append("## G: is coverage consistent with the target?\n")
    o.append("The share of test rows whose set holds the truth, \"none of these\" counting as a label. Coverage is "
             "consistent with the target when the 95%% interval reaches it, the pre-registered reading. That does not "
             "show coverage at the target or above: the next column asks for that, the interval's lower end at the "
             "target or above. The last column deals the %d rows at random into calibration and test 1,000 times, "
             "where the theory promises the target.\n" % rep["rows"]["all"])
    o.append("| score | target | coverage on test | consistent with it | shown to reach it | mean over random deals |"
             "\n|---|---|---|---|---|---|")
    for score, s in rep["scores"].items():
        for name, g in s["guarantee"].items():
            o.append("| %s | %s | %s%% [%s, %s] | %s | %s | %s%% |" % (
                NAMES[score], name, g["coverage"], g["ci95"][0], g["ci95"][1],
                "yes" if g["consistent"] else "**no**", "yes" if g["reaches"] else "no",
                g["resplit"]["mean"]))
    o.append("")

    o.append("## How well each score ranks the truth\n")
    o.append("Top label is the truth: the share of test rows where the score's first choice, \"none of these\" "
             "included, is the truth. The two p(none) columns are the mean probability it gives \"none of these\" "
             "on rows where none is right and on rows where an option is. For a letter score, the last column is "
             "how much of the model's next-token probability sits on a letter at all.\n")
    o.append("| score | top label is the truth | mean p(truth) | p(none) when none is right | p(none) when an "
             "option is right | probability on a letter |\n|---|---|---|---|---|---|")
    for score, sc in rep["scores"].items():
        r = sc["ranking"]
        o.append("| %s | %s%% | %s | %s | %s | %s |" % (
            NAMES[score], r["top_is_truth"], r["mean_p_truth"], cell(r["mean_p_none_when_none"], ""),
            cell(r["mean_p_none_when_right"], ""),
            "—" if r["letter_mass"] is None else "%.1f%%" % (100 * r["letter_mass"])))
    o.append("")

    o.append("## The systems at each level\n")
    o.append("- **Questions:** rows where a menu is shown. **No command:** rows whose set is only \"none of these\".\n"
             "- **Perfect picker:** the person takes the right option whenever it is shown, and \"none of these\" "
             "otherwise (KnowNo's own assumption).\n"
             "- **Simulated picker:** the 9B's picks; — where some of that system's menus were never put to it.\n"
             "- **Wrong:** rows where a command that is not right is handed over.\n")
    o.append("| score | level | coverage | questions | no command | options on a menu | right / wrong, perfect picker | "
             "right / wrong, simulated picker |\n|---|---|---|---|---|---|---|---|")
    for score, s in rep["scores"].items():
        for name, lv in s["levels"].items():
            picked = ("%s%% / %s%%" % (lv["right_picked"], lv["wrong_picked"]) if lv["right_picked"] is not None
                      else "— (%d not picked)" % lv["picks_missing"])
            o.append("| %s | %s | %s%% | %s%% | %s%% | %s | %s%% / %s%% | %s |" % (
                NAMES[score], level_label(name, lv), lv["coverage"], lv["asks"], lv["abstains"],
                cell(lv["menu_size"], ""), lv["right_perfect"], lv["wrong_perfect"], picked))
    o.append("\n**Answer anyway (secondary):** the same systems, giving the best-scored option's command where the "
             "set is only \"none of these\".\n")
    o.append("| score | level | questions | right / wrong, perfect picker | right / wrong, simulated picker |\n|---|---|---|---|---|")
    for score, s in rep["scores"].items():
        for name, lv in s["levels"].items():
            a = lv["anyway"]
            picked = ("%s%% / %s%%" % (a["right_picked"], a["wrong_picked"]) if a["right_picked"] is not None
                      else "— (%d not picked)" % lv["picks_missing"])
            o.append("| %s | %s | %s%% | %s%% / %s%% | %s |" % (
                NAMES[score], level_label(name, lv), lv["asks"], a["right_perfect"], a["wrong_perfect"], picked))
    o.append("")

    if rep["E"]:
        o.append("## E: does KnowNo's own score ask less than the verifier at the same level?\n")
        for m, levels in rep["E"].items():
            for name, c in levels.items():
                o.append("- %s against V at %s: questions %s" % (
                    NAMES[m], name, cmp_text(c, ("asks more", "asks less", "tied"))))
        o.append("")

    o.append("## Q and R: the menu against what we have, at about the same number of questions\n")
    for score, levels in rep["readings"].items():
        o.append("### %s\n" % NAMES[score])
        for name, e in levels.items():
            o.append("**Matched to %s** (level %d%%: questions on %s%% of test rows, no command on %s%%; %s: %s%% "
                     "right, questions on %s%%)\n" % (e["rival"], round(100 * e["level"]), e["asks"], e["abstains"],
                                                      e["rival"], e["rival_right"], e["rival_asks"]))
            for key, title, _ in BEHAVIOURS:
                b = e[key]
                o.append("*%s*\n" % title.capitalize())
                o.append("- **Q, perfect picker:** %s%% right, %s%% wrong. Against %s: %s" % (
                    b["perfect_right"], b["perfect_wrong"], e["rival"], cmp_text(b["Q"])))
                o.append("  - against the verifier's pick with no question: %s" % cmp_text(b["perfect_vs_pick_only"]))
                if "not_picked" in b:
                    o.append("- **R, simulated picker:** not available: %d of this system's menus were never put to "
                             "the picker.\n" % b["not_picked"])
                    continue
                o.append("- **R, simulated picker:** %s%% right, %s%% wrong." % (b["picked_right"], b["picked_wrong"]))
                o.append("  - against the same system with a perfect picker: %s" % cmp_text(b["R_vs_perfect"]))
                o.append("  - against %s: %s" % (e["rival"], cmp_text(b["R_vs_rival"])))
                o.append("  - against the verifier's pick with no question: %s" % cmp_text(b["R_vs_pick_only"]))
                if "by_tier" in b:
                    o.append("  - by tier, perfect / simulated: %s" % ", ".join(
                        "%s %s%% / %s%%" % (t, b["by_tier"][t]["perfect"], b["by_tier"][t]["picked"]) for t in TIERS))
                o.append("")
    if not rep["readings"]:
        o.append("No score is ready.\n")

    o.append("## The simulated picker on every row's full menu (descriptive)\n")
    for sp in ("test", "val"):
        p = rep["picker_full"][sp]
        if p["not_picked"]:
            o.append("- %s: %d of %d menus not picked yet." % (sp, p["not_picked"], p["rows"] - p["no_option"]))
            continue
        rs, nr = p["right_shown"], p["none_right"]
        n_rs, n_nr = sum(rs.values()), sum(nr.values())
        o.append("- **%s.** Right option shown on %d rows: the picker took it on %s%%, another option on %s%%, "
                 "\"none of these\" on %s%% (%d replies named no letter). No right option on %d rows: it said "
                 "\"none of these\" on %s%% and took an option on %s%%." % (
                     sp, n_rs, L.pct(rs.get("right", 0), n_rs), L.pct(rs.get("wrong", 0), n_rs),
                     L.pct(rs.get("none", 0), n_rs), rs.get("unparsed", 0) + nr.get("unparsed", 0), n_nr,
                     L.pct(nr.get("none", 0), n_nr), L.pct(nr.get("option", 0), n_nr)))
        o.append("  - by options on the menu, right taken when shown: %s" % ", ".join(
            "%s: %s%% of %d" % (k, L.pct(v["right"], v["shown"]), v["shown"]) for k, v in sorted(p["by_size"].items())))
        if p["by_budget"]:
            o.append("  - by whether its reasoning %s: %s" % ("ran into the 1,024-token budget", "; ".join(
                "%s, right taken on %s%% of %d and \"none of these\" said on %s%% of %d" % (
                    k, L.pct(v["right_taken"], v["right_shown"]), v["right_shown"],
                    L.pct(v["none_said"], v["none_right"]), v["none_right"])
                for k, v in sorted(p["by_budget"].items()))))
    if "always_ask" in rep:
        a = rep["always_ask"]
        o.append("\nAsking on every row with its full menu: **%s%% right, %s%% wrong** with the simulated picker; "
                 "%s%% right with a perfect one.\n" % (a["picked_right"], a["picked_wrong"], a["perfect_right"]))
        for name, c in a["vs"].items():
            o.append("- against %s: %s" % (name, cmp_text(c)))
    o.append("")

    o.append(TEXT["yes_only_title"])
    o.append(TEXT["yes_only_intro"])
    o.append("| system | right | wrong | nothing |\n|---|---|---|---|")
    for name in ("the single answer", "the verifier's pick, no question"):
        h = rep["have"][name]
        o.append("| %s | %s%% | %s%% | 0.0%% |" % (name, h["test"], h["wrong_test"]))
    for title, v in rep["top_only"].items():
        o.append("| answer only on a yes, %s | %s%% | %s%% | %s%% |" % (title, v["right"], v["wrong"], v["nothing"]))
    o.append("")
    if "open_question" in rep:
        o.extend(render_open_question(rep["open_question"], rep))

    o.append("## Other readings (descriptive, V with a perfect picker)\n")
    o.append("| reading | level | coverage | questions | no command | right | most that reading can reach |\n|---|---|---|---|---|---|---|")
    for title, v in rep["descriptive"].items():
        for name in FIXED:
            o.append("| %s | %s | %s%% | %s%% | %s%% | %s%% | %s%% |" % (
                title, name, v[name]["coverage"], v[name]["asks"], v[name]["abstains"], v[name]["right_perfect"],
                v["ceiling"]))
    o.append("")
    o.append("## The curve (test, perfect picker)\n")
    for score in ("V", "M_served"):
        if score in rep["scores"]:
            o.append("**%s**\n\n| level | coverage | questions | no command | right / wrong | answer anyway: right / wrong |\n"
                     "|---|---|---|---|---|---|" % NAMES[score])
            for c in rep["scores"][score]["curve"]:
                o.append("| %d%% | %s%% | %s%% | %s%% | %s%% / %s%% | %s%% / %s%% |" % (
                    round(100 * c["level"]), c["coverage"], c["asks"], c["abstains"], c["right_perfect"],
                    c["wrong_perfect"], c["anyway_right_perfect"], c["anyway_wrong_perfect"]))
            o.append("")
    o.append("## By tier (test)\n")
    o.append("| system | T1 | T2 | T3 |\n|---|---|---|---|")
    for name, h in rep["have"].items():
        o.append("| %s | %s%% | %s%% | %s%% |" % (name, h["by_tier"]["T1"], h["by_tier"]["T2"], h["by_tier"]["T3"]))
    o.append("")
    return "\n".join(o) + "\n"


def headline(rep):
    name = MATCHED[0][0]                                          # the level matched to the rule's question rate
    r = rep["readings"].get("V", {}).get(name)
    if not r:
        return "report: no score ready"
    m = r["main"]
    return "report: V matched to %s questions: perfect %s%%, picked %s, the rule %s%% (test)" % (
        name.replace("asks~", ""), m["perfect_right"], ("%s%%" % m["picked_right"]) if "picked_right" in m else "n/a",
        r["rival_right"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default=str(L.RUN))
    args = ap.parse_args(argv)
    run = pathlib.Path(args.run)
    rep = build(run)
    (run / "report.json").write_text(json.dumps(rep, indent=1, default=str) + "\n", encoding="utf-8")
    (run / "report.md").write_text(render(rep), encoding="utf-8")
    print(headline(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
