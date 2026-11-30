#!/usr/bin/env python3
"""KnowNo on vimBot, step 0 (CPU): each row's options, their truth, and what the systems we have do on it.

Reads the served 4B's rows exactly as the 2026-11-08 report on its systems does (scripts/sys4b/report4b.py's
rows_a): the first 32 of its 128 served samples per row, each sample's sandbox result, every distinct command's
verifier score and verdict, its single answer, and the one dialogue per row (question, simulated reply, answer after it).
Nothing is sampled, scored or executed here.

Writes, under --run:

    options.jsonl     per row: the result classes among the first 8 samples (k8), the command texts among them (t8),
                      the result classes among the first 32 (k32), and `base`: the single answer, the deployed 5-of-8 rule,
                      the verifier-gated ask and the verifier's pick on those same first 8 samples
    menus_full.jsonl  per row with at least one class: the menu of all its classes, for the simulated picker

    python scripts/knowno/prep.py --run runs/knowno_2026-11-13
"""
import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import knowno_lib as L                                            # noqa: E402


def load_served_rows():
    """({id: row}, split ids) from the 4B systems run, by its own loader."""
    sys.path.insert(0, str(L.REPO / "scripts" / "sys4b"))
    import report4b as R4
    S, A, RA, F = R4.S, R4.A, R4.RA, R4.F
    cases = {sp: A.cases(sp) for sp in A.SPLITS}
    rows = R4.rows_a(S.ROOT / "a", cases)
    ids = RA.split_ids(rows, cases)
    fewer = R4.fewer_values(rows, ids)                            # the verifier-gated ask's tau, from the choosing rows
    rule_mean = RA.draws(rows)
    for i, r in rows.items():
        seen = F.view(r, range(L.K))
        rule = F.at_threshold(r, seen, F.RULE_T)
        gate = F.gated(r, seen, fewer["tau"], True)
        r["base"] = {"direct": r["direct"], "real": r["real"], "placebo": r["placebo"], "dialogue": bool(r["dialogue"]),
                     "rule_one": [rule[0], rule[1]], "rule_mean": [rule_mean[i][0], rule_mean[i][1]],
                     "gate_one": [gate[0], gate[1]], "gate_mean": fewer["V"][i],
                     "pick_one": (r["label"][seen[2]] if seen[2] is not None else 0),
                     "top8": seen[0]}
    return rows, ids, fewer["tau"]


def option_row(r, part):
    return {"id": r["id"], "split": r["split"], "tier": r["tier"], "part": part, "base": r["base"],
            "k8": L.classes_by_result(r, L.K), "t8": L.options_by_text(r, L.K), "k32": L.classes_by_result(r, 32),
            "failed8": sum(r["results"][n] is None for n in range(L.K))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default=str(L.RUN))
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows of each split (a dry run)")
    args = ap.parse_args(argv)
    run = pathlib.Path(args.run)
    rows, ids, tau = load_served_rows()
    part = {i: "choosing" for i in ids["choosing"]}
    part.update({i: "untouched" for i in ids["untouched"]})
    part.update({i: "test" for i in ids["test"]})
    order = ids["val"] + ids["test"]
    if args.limit:
        order = ids["val"][:args.limit] + ids["test"][:args.limit]
    out = [option_row(rows[i], part[i]) for i in order]
    L.write_jsonl(run / "options.jsonl", out)
    menus = [{"id": o["id"], "tier": "full", "menu": sorted(c["key"] for c in o["k8"])} for o in out if o["k8"]]
    L.write_jsonl(run / "menus_full.jsonl", menus)
    (run / "prep.json").write_text('{"tau": %r, "rows": %d, "menus_full": %d}\n' % (tau, len(out), len(menus)),
                                   encoding="utf-8")
    print("prep: %d rows (%d val, %d test), %d with at least one option; verifier-gated tau %.3f" % (
        len(out), sum(o["split"] == "val" for o in out), sum(o["split"] == "test" for o in out), len(menus), tau))
    return 0


if __name__ == "__main__":
    sys.exit(main())
