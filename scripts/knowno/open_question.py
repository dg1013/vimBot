#!/usr/bin/env python3
"""KnowNo on vimBot, post hoc (CPU): the same sets, with the open clarifying question in place of the menu.

Not pre-registered. Asked for on 2026-11-14, after the run: KnowNo's question here was always a menu, so
what does its trigger do with the question we have? The 2026-11-08 run put that question to every row (the model's
question, the simulated user's reply in words, the model's command after it), and prep.py kept whether that command
was right (`base.real`). So where a system asks, the row comes to what its dialogue came to, exactly as the rows of
the deployed rule and of the verifier-gated ask are built. No model is called and nothing is executed.

Three readings, all from files already on disk. report.py calls build() and prints them as one section:

    systems      each matched system, asking the open question where it showed a menu. A set that is only "none of
                 these" gives no command (as pre-registered), or is asked about too: a menu cannot help where no
                 option is believed, a reply in words can
    by_action    the rows a system answers alone, asks about and gives nothing on, and how often each way of ending
                 such a row is right. It shows which rows the open question pays on
    yes_or_ask   no level at all: the best-scored option when it outscores "none of these" (the verifier says yes
                 to it), otherwise the open question. By sandbox result and by command text
"""
import collections
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import knowno_lib as L                                            # noqa: E402

VARIANTS = (("nothing", "nothing where the set is only \"none of these\""),
            ("asked", "asked where the set is only \"none of these\" too"))
ACTIONS = (("answer", "answers alone"), ("ask", "asks"), ("abstain", "only \"none of these\""))
KINDS = (("k8", "options by sandbox result (failed samples dropped)"),
         ("t8", "options by command text (nothing executed)"))
PARTS = (("test", "test v2"), ("untouched", "val, untouched"), ("choosing", "val, choosing"))
NOTHING = {"right": 0, "asked": 0, "wrong": 0, "nothing": 1}
N_BOOT = 10000                          # resamples per interval: as many as the pre-registered readings use


def after_question(base):
    """(right, asked) once the open question is put to a row: what its one dialogue came to. A row whose question
    came back empty has no dialogue; real use answers it directly, and that is no question asked."""
    return (base["real"], 1) if base["dialogue"] else (base["direct"], 0)


def end(right, asked=0):
    """A row that ends with a command handed over: right, or a wrong one given."""
    return {"right": right, "asked": asked, "wrong": 1 - right, "nothing": 0}


def with_open_question(rows, options, ask_on_none):
    """{row id: how the row ends} for one KnowNo system (run_system's rows) that asks the open question where it
    showed a menu. A lone surviving option is still given as the answer. A set that is only "none of these" gives
    nothing, or with ask_on_none is asked about too."""
    out = {}
    for i, r in rows.items():
        if r["action"] == "answer":
            out[i] = end(r["perfect"])
        elif r["action"] == "ask" or ask_on_none:
            out[i] = end(*after_question(options[i]["base"]))
        else:
            out[i] = dict(NOTHING)
    return out


def rates(ended, ids):
    """Questions, right, wrong and nothing, in percent of the rows; each counted, so they need not sum to 100.0."""
    n = len(ids)
    return {"asks": L.pct(sum(ended[i]["asked"] for i in ids), n),
            "right": L.pct(sum(ended[i]["right"] for i in ids), n),
            "wrong": L.pct(sum(ended[i]["wrong"] for i in ids), n),
            "nothing": L.pct(sum(ended[i]["nothing"] for i in ids), n)}


def best_option_right(opts, p):
    """1 when the best-scored option, "none of these" left out, is right; 0 for a row with no option."""
    if not opts:
        return 0
    best = min((o["key"] for o in opts), key=lambda y: (-p[y], y))
    return int(best in L.truth_keys(opts))


def by_action(rows, options, opts, probs, ids, n_boot=None):
    """The rows a system answers alone, asks about and gives nothing on: how many, and how often each way of ending
    such a row is right, in percent of those rows. menu_picked is None when one of those menus was never picked from.
    open_vs_best is the open question against handing over the best-scored option, paired over the group's rows: the
    shares alone invite reading a gap that the rows do not carry."""
    out = collections.OrderedDict()
    for action, _ in ACTIONS:
        sub = [i for i in ids if rows[i]["action"] == action]
        n = len(sub)
        picked = [rows[i]["picked"] for i in sub]
        asked = {i: after_question(options[i]["base"])[0] for i in sub}
        best = {i: best_option_right(opts[i], probs[i]) for i in sub}
        out[action] = {
            "rows": n, "share": L.pct(n, len(ids)),
            "has_right": L.pct(sum(bool(L.truth_keys(opts[i])) for i in sub), n),
            "open_question": L.pct(sum(asked.values()), n),
            "best_option": L.pct(sum(best.values()), n),
            "direct": L.pct(sum(options[i]["base"]["direct"] for i in sub), n),
            "pick_only": L.pct(sum(options[i]["base"]["pick_one"] for i in sub), n),
            "menu_perfect": L.pct(sum(rows[i]["perfect"] for i in sub), n),
            "menu_picked": L.pct(sum(picked), n) if n and all(v is not None for v in picked) else None,
            "open_vs_best": L.compare(best, asked, sub, n_boot=N_BOOT if n_boot is None else n_boot) if n else None}
    return out


def yes_or_ask(options, kind):
    """{row id: (right, asked)} with no level to choose: the best-scored option's command when it outscores "none of
    these", otherwise the open question. The half that asks nothing is report.py's "answer only on a yes": at a
    cut-off of zero every set is its top label alone."""
    out = {}
    for i, o in options.items():
        opts = o[kind]
        action, menu, _ = L.decide(L.probs_v(opts), 0.0)
        out[i] = (int(menu[0] in L.truth_keys(opts)), 0) if action == "answer" else after_question(o["base"])
    return out


def yes_or_ask_entry(options, ids, kind, have, n_boot):
    """yes_or_ask on test and on the two parts of val, each against every system we have, paired over the rows. Val
    is split because the verifier's checkpoint was chosen on the choosing rows."""
    got = yes_or_ask(options, kind)
    right = {i: v[0] for i, v in got.items()}
    out = collections.OrderedDict()
    for part, _ in PARTS:
        sub = ids[part]
        if not sub:
            continue
        asked = [i for i in sub if got[i][1]]
        out[part] = {
            "rows": len(sub), "asks": L.pct(len(asked), len(sub)), "right": L.pct(sum(right[i] for i in sub), len(sub)),
            "asked_rows": {"rows": len(asked), "open_question": L.pct(sum(right[i] for i in asked), len(asked)),
                           "direct": L.pct(sum(options[i]["base"]["direct"] for i in asked), len(asked)),
                           "pick_only": L.pct(sum(options[i]["base"]["pick_one"] for i in asked), len(asked))},
            "vs": collections.OrderedDict(
                (name, L.compare(r, right, sub, n_boot=n_boot)) for name, (r, _) in have.items())}
    return out


def build(run, have, matched, scores, n_boot=None):
    """The three readings from a run's files, or None when prep.py's rows carry no dialogue to read.

    have: report.have_now's {name: ({row id: right}, {row id: asked})}, the systems we have on the same 8 samples.
    matched: ((level name, the system that level is matched to), ...). scores: the scores whose systems are read; one
    whose file is missing is left out."""
    n_boot = N_BOOT if n_boot is None else n_boot
    options = L.load_options(run)
    if not all("real" in o["base"] and "dialogue" in o["base"] for o in options.values()):
        return None
    ids = L.ids_by(options)
    cal, test = ids["val"], ids["test"]
    picks = L.load_picks(run)
    k8 = {i: o["k8"] for i, o in options.items()}
    every = {i: after_question(o["base"]) for i, o in options.items()}
    out = {"no_dialogue": {sp: sum(not options[i]["base"]["dialogue"] for i in ids[sp]) for sp in ("val", "test")},
           "every_row": {sp: {"asks": L.pct(sum(every[i][1] for i in ids[sp]), len(ids[sp])),
                              "right": L.pct(sum(every[i][0] for i in ids[sp]), len(ids[sp]))}
                         for sp in ("val", "test")},
           "systems": collections.OrderedDict(), "yes_or_ask": collections.OrderedDict()}
    for score in scores:
        probs = L.load_probs(run, options, score)
        if probs is None:
            continue
        levels = L.system_levels(cal, k8, probs)
        per = collections.OrderedDict()
        for name, rival in matched:
            _, rows = L.run_system(cal, ids["all"], k8, probs, round(1.0 - levels[name], 2), picks)
            on_test = {i: rows[i] for i in test}
            menu = collections.OrderedDict(perfect={i: rows[i]["perfect"] for i in test})
            if all(rows[i]["picked"] is not None for i in test):
                menu["picked"] = {i: rows[i]["picked"] for i in test}
            entry = {"level": levels[name], "rival": rival,
                     "menu_asks": L.pct(sum(rows[i]["action"] == "ask" for i in test), len(test)),
                     "variants": collections.OrderedDict(),
                     "by_action": {sp: by_action(rows, options, k8, probs, ids[sp], n_boot) for sp in ("test", "val")}}
            for key, _ in VARIANTS:
                ended = with_open_question(on_test, options, key == "asked")
                right = {i: ended[i]["right"] for i in test}
                v = rates(ended, test)
                v["vs"] = collections.OrderedDict(
                    (h, L.compare(r, right, test, n_boot=n_boot)) for h, (r, _) in have.items())
                v["vs_menu"] = collections.OrderedDict(
                    (who, L.compare(m, right, test, n_boot=n_boot)) for who, m in menu.items())
                entry["variants"][key] = v
            per[name] = entry
        out["systems"][score] = per
    for kind, _ in KINDS:
        out["yes_or_ask"][kind] = yes_or_ask_entry(options, ids, kind, have, n_boot)
    return out
