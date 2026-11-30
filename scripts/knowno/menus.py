#!/usr/bin/env python3
"""KnowNo on vimBot (CPU): the menus one score's system shows, for the simulated picker.

For a score (--tier v: the verifier; m_served, m_base: the lettered-option score of mcqa.py) this takes the cut-off
at each level from the calibration rows (all of val), decides every row, and writes each distinct menu the system
would put to a person: the classes in the row's set, "none of these" being always the menu's last line. Levels: the
three fixed ones and the two matched to a question rate (knowno_lib.system_levels). The picker skips menus it has
already been shown, so a menu that equals a row's full menu costs nothing more.

    python scripts/knowno/menus.py --run runs/knowno_2026-11-13 --tier v
"""
import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import knowno_lib as L                                            # noqa: E402

TIER_SCORE = {"v": "V", "m_served": "M_served", "m_base": "M_base"}


def menus_for(options, probs, ids_cal, ids_all):
    """[{id, menu, levels}] over every level, one row per distinct (row, menu)."""
    k8 = {i: o["k8"] for i, o in options.items()}
    out = {}
    for name, level in L.system_levels(ids_cal, k8, probs).items():
        _, rows = L.run_system(ids_cal, ids_all, k8, probs, round(1.0 - level, 2))
        for i, r in rows.items():
            if r["action"] == "ask":
                key = (i, L.menu_key(r["menu"]))
                out.setdefault(key, {"id": i, "menu": sorted(r["menu"]), "levels": []})["levels"].append(name)
    return list(out.values())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default=str(L.RUN))
    ap.add_argument("--tier", choices=sorted(TIER_SCORE), required=True)
    ap.add_argument("--limit", type=int, default=0, help="accepted for the driver; the options file is already cut")
    args = ap.parse_args(argv)
    run = pathlib.Path(args.run)
    options = L.load_options(run)
    ids = L.ids_by(options)
    probs = L.load_probs(run, options, TIER_SCORE[args.tier])
    if probs is None:
        print("menus: the %s score is missing or does not cover every row; no menus written" % TIER_SCORE[args.tier])
        return 1
    menus = [dict(m, tier=args.tier) for m in menus_for(options, probs, ids["val"], ids["all"])]
    L.write_jsonl(run / ("menus_%s.jsonl" % args.tier), menus)
    picked = L.load_picks(run)
    new = sum((m["id"], L.menu_key(m["menu"])) not in picked for m in menus)
    print("menus: tier %s, %d distinct menus over %d rows, %d not yet put to the picker" % (
        args.tier, len(menus), len({m["id"] for m in menus}), new))
    return 0


if __name__ == "__main__":
    sys.exit(main())
