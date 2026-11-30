#!/usr/bin/env python3
"""The verifier's pick among 8 samples, with and without 8 BM25 examples, on the served 4B (CPU).

By a plan fixed before the run. No new generation. sys4b's arm b drew 16 samples per row from the prompt with
the 8 examples, and its arm a holds 32 per row from the plain prompt. Each distinct sample carries the 4B verifier's score
(always on the plain prompt) and the box's verdict. Every estimator is the arms' own: scripts/retr27b/fewer.py's draws and
pick, scripts/serve27b/pool27b.py's paired bootstrap and one run, report4b.py's loaders and V. Everything this reports is
descriptive, because every row has been read before.

    python scripts/pick_examples/pick_examples.py      # -> runs/pick_examples_2026-11-11/report.md, report.json
"""
import argparse
import json
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts" / "sys4b"))
import report4b as R                                              # noqa: E402  puts ask27b, retr27b and serve27b on the path

F, P, RA, A, S = R.F, R.P, R.RA, R.A, R.S
OUT = REPO / "runs" / "pick_examples_2026-11-11"
ARMS = {"a": ("without examples", "the served 4B, one answer"),
        "b": ("with 8 examples", "the served 4B with 8 examples, one answer")}


def pick_only(row, seen):
    """(right, asked) for the pick that never asks: the verifier's top sample, or the single answer when none parsed."""
    if seen[2] is None:
        return row["direct"], 0
    return row["label"][seen[2]], 0


def any_right(row, idxs):
    """1 if any parsed sample among these is right: coverage, the ceiling of any pick."""
    cands = {tuple(row["samples"][n]) for n in idxs if row["samples"][n] is not None}
    return int(any(row["label"][c] for c in cands))


def system(rows, ids):
    """One arm's single answer, pick, V and coverage, row by row: means of draws and one run (the first 8)."""
    sets = {i: F.draw_sets(r) for i, r in rows.items()}
    many = {i: [F.view(r, s) for s in sets[i]] for i, r in rows.items()}
    first = {i: F.view(r, range(F.K)) for i, r in rows.items()}
    pick = F.Arm(rows, many, first, pick_only)
    v = R.fewer_values(rows, ids)
    cover = {i: statistics.fmean(any_right(r, s) for s in sets[i]) for i, r in rows.items()}
    cover_one = {i: any_right(r, range(F.K)) for i, r in rows.items()}
    reading = ids["untouched"] + ids["test"]
    draws = [(i, n) for i in reading for n in range(len(sets[i]))]
    covered = [(i, n) for i, n in draws if any_right(rows[i], sets[i][n])]
    return {"direct": {i: r["direct"] for i, r in rows.items()}, "pick": pick.value, "pick_one": pick.one,
            "V": v["V"], "V_one": v["V_one"], "tau": v["tau"], "cover": cover, "cover_one": cover_one,
            "no_parse_draws": sum(1 for i, n in draws if many[i][n][2] is None), "draws": len(draws),
            "pick_right_when_covered": round(100 * statistics.fmean(pick_only(rows[i], many[i][n])[0] for i, n in covered), 1)
            if covered else None}


def check(arm, sysm, ids):
    """V and the single answer rebuilt here must be the arm's published figures."""
    rep = json.loads((S.ROOT / arm / "report.json").read_text(encoding="utf-8"))
    for part in ("untouched", "test"):
        if F.pct_of(sysm["V"], ids[part]) != rep["fewer"]["arms"]["V"][part]:
            raise SystemExit("arm %s: V on %s is not the published figure" % (arm, part))
        if P.mean(sysm["direct"], ids[part]) != rep["systems"][ARMS[arm][1]][part]:
            raise SystemExit("arm %s: the single answer on %s is not the published figure" % (arm, part))


def build():
    cases = {sp: A.cases(sp) for sp in A.SPLITS}
    loaded = {"a": R.rows_a(S.ROOT / "a", cases), "b": R.rows_bc(S.ROOT / "b", cases, "b")}
    arms = {}
    for arm, rows in loaded.items():
        ids = RA.split_ids(rows, cases)
        arms[arm] = system(rows, ids)
        check(arm, arms[arm], ids)
    ids_b = RA.split_ids(loaded["b"], cases)
    parts = R.common_parts({"untouched": ids_b["untouched"], "test": ids_b["test"]}, loaded["a"], loaded["b"])
    a, b = arms["a"], arms["b"]

    def rd(x, y, one_x, one_y):
        return P.reading(x, y, parts, one_x, one_y)

    comparisons = {
        "the pick with examples vs the pick without": rd(a["pick"], b["pick"], a["pick_one"], b["pick_one"]),
        "the pick with examples vs its single answer with examples": rd(b["direct"], b["pick"], b["direct"], b["pick_one"]),
        "the pick without examples vs the served 4B's single answer": rd(a["direct"], a["pick"], a["direct"], a["pick_one"]),
        "the pick with examples vs the served 4B's single answer": rd(a["direct"], b["pick"], a["direct"], b["pick_one"]),
        "V vs the pick, with examples": rd(b["pick"], b["V"], b["pick_one"], b["V_one"]),
        "V vs the pick, without examples": rd(a["pick"], a["V"], a["pick_one"], a["V_one"]),
        "any of the 8 right, with examples vs without": rd(a["cover"], b["cover"], a["cover_one"], b["cover_one"]),
    }
    table = {}
    for arm in ("a", "b"):
        s = arms[arm]
        for name, key in (("single answer", "direct"), ("pick, mean of 20 draws", "pick"), ("pick, one run", "pick_one"),
                          ("V", "V"), ("any of the 8 right", "cover")):
            table["%s, %s" % (name, ARMS[arm][0])] = {p: P.mean(s[key], ids) for p, ids in parts.items()}
    return {"rows": {p: len(ids) for p, ids in parts.items()}, "systems": table, "comparisons": comparisons,
            "no_parse_draws": {ARMS[k][0]: [arms[k]["no_parse_draws"], arms[k]["draws"]] for k in arms},
            "pick_right_when_covered": {ARMS[k][0]: arms[k]["pick_right_when_covered"] for k in arms},
            "tau": {ARMS[k][0]: arms[k]["tau"] for k in arms}}


def fmt(r):
    return "%+.1f [%+.1f, %+.1f]" % (r["diff_pts"], r["ci95"][0], r["ci95"][1])


def render(rep):
    n = rep["rows"]
    L = ["# The verifier's pick with 8 BM25 examples, on the served 4B", "",
         "By a plan fixed before the run; built by `scripts/pick_examples/pick_examples.py` from sys4b's arms a and b, with no new "
         "generation. %d untouched val rows and %d test rows. **Every figure here is descriptive:** every row had been read "
         "before." % (n["untouched"], n["test"]), "",
         "| system | untouched | test |", "|---|---|---|"]
    for name, v in rep["systems"].items():
        L.append("| %s | %s%% | %s%% |" % (name, v["untouched"], v["test"]))
    L += ["", "Paired bootstrap over the pooled rows and each slice; the one run is the first 8 samples, with exact McNemar.", "",
          "| comparison | pooled | untouched | test | one run |", "|---|---|---|---|---|"]
    for name, r in rep["comparisons"].items():
        o = r["one_run"]
        L.append("| %s | **%s** | %s | %s | %+.1f, +%d / −%d, p %.3g |" % (
            name, fmt(r["pooled"]), fmt(r["untouched"]), fmt(r["test"]), o["diff_pts"], o["gained"], o["lost"], o["p"]))
    L += [""]
    for arm, (bad, total) in rep["no_parse_draws"].items():
        L.append("- %s: %d of %d draws had no parsed sample and took the single answer." % (arm.capitalize(), bad, total))
    for arm, share in rep["pick_right_when_covered"].items():
        L.append("- %s: where some sample in the draw is right, the pick is right on %s%%." % (arm.capitalize(), share))
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    rep = build()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    (out / "report.md").write_text(render(rep), encoding="utf-8")
    print(render(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
