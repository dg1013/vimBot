#!/usr/bin/env python3
"""KnowNo on vimBot, descriptive: where the simulated picker turns the right option down, by category (stdlib only).

The report says how often the picker takes the right option from a row's full menu. This says where it does not:
per category, the rows whose full menu held the right option and what the picker did with it. It reads a run's
options.jsonl and picks.jsonl, and the split's cases for their categories, so it works on either run's folder: the
served 4B's (runs/knowno_2026-11-13) or the trained 27B's. Val by default. No model is called and nothing is executed.

    python scripts/knowno27b/by_category.py --run runs/knowno27b_2026-11-14            # writes picker_by_category.md
    python scripts/knowno27b/by_category.py --run runs/knowno_2026-11-13 --no-write    # the 4B's run, printed only
"""
import argparse
import collections
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k27                                                        # noqa: E402

L = k27.L


def by_category(options, picks, category, split="val"):
    """[{category, shown, taken, another, none}], the most-missed category first. A row counts when its full menu
    holds the right option and was put to the picker. `none` is "none of these" or a reply that named no letter of
    the menu: no command either way."""
    out = collections.OrderedDict()
    for i, o in options.items():
        right = L.truth_keys(o["k8"])
        if o["split"] != split or not right:
            continue
        pick = picks.get((i, L.menu_key([c["key"] for c in o["k8"]])))
        if pick is None:
            continue
        row = out.setdefault(category[i], {"category": category[i], "shown": 0, "taken": 0, "another": 0, "none": 0})
        row["shown"] += 1
        row["taken" if pick in right else "none" if pick in (L.NONE, "") else "another"] += 1
    return sorted(out.values(), key=lambda r: (-missed(r), -r["shown"], r["category"]))


def missed(row):
    """The share of a category's rows where the right option was shown and not taken."""
    return (row["shown"] - row["taken"]) / row["shown"]


def render(rows, split, run):
    shown, taken = sum(r["shown"] for r in rows), sum(r["taken"] for r in rows)
    lines = ["# The simulated picker's misses by category (%s, descriptive)\n" % split,
             "From `%s`: rows whose full menu held the right option, and what the picker did with it. "
             "\"None of these\" includes a reply that named no letter of the menu.\n" % pathlib.Path(run).name,
             "| category | right option shown | not taken | took another option | said \"none of these\" |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append("| %s | %d | %.1f%% | %d | %d |"
                     % (r["category"], r["shown"], 100 * missed(r), r["another"], r["none"]))
    if rows:
        lines.append("| all | %d | %.1f%% | %d | %d |" % (shown, 100 * (shown - taken) / shown,
                                                         sum(r["another"] for r in rows), sum(r["none"] for r in rows)))
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default=str(k27.RUN))
    ap.add_argument("--split", default="val", choices=("val", "test"))
    ap.add_argument("--no-write", action="store_true", help="print the table and write no file")
    args = ap.parse_args(argv)
    run = pathlib.Path(args.run)
    import report4b as R4                                         # the cases, by the loader the runs' rows came from
    category = {c["id"]: c["category"] for c in R4.A.cases(args.split)}
    text = render(by_category(L.load_options(run), L.load_picks(run), category, args.split), args.split, run)
    if not args.no_write:
        name = "picker_by_category.md" if args.split == "val" else "picker_by_category_%s.md" % args.split
        (run / name).write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
