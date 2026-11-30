#!/usr/bin/env python3
"""Refresh the split files by id after a curation pass, never reassigning.

2026-09-04: `build_splits.py` is not stable under deletion — a
rebuild after the test-slice verification would have kept only 74 of the
364 verified test rows. The split files are therefore the frozen reference,
and this is the only way they change: rows no longer in the corpus are
dropped, rows whose case fields changed (a human edit, a promotion) are
refreshed from the corpus, split-only fields such as `needs_review` are
kept, and every other line is left byte-identical. A full rebuild needs a
new verification pass and a record of why.

Newly authored rows are a separate problem: they are in the corpus but in
no split file, so they would never train. `--add-new <split>` appends them,
and because the split files are frozen it will only ever add to the split
you name — test and val hold verified rows and are not somewhere new,
unreviewed cases should appear. It refuses any row that would leak — a
buffer, a normalized instruction or a gold command that already appears in
either of the OTHER two splits (the split rules keep a command inside one split).

Both guards compare on the ALLOCATOR's keys, not on raw strings: two buffers
that differ only by a final newline are one template to `norm_buffer` and to
`evaluate.py`, and a gold command is normalized the way `build_splits` does it
(a leading `:` and outer whitespace dropped in ex mode, `<C-a>`/`<C-A>` folded
in keys mode). Comparing bytes here is how `1\n2\n3\n4\n5` in test and
`1\n2\n3\n4\n5\n` in train came to be one template on both sides of the
boundary (2026-09-06): the mined corpora store no final newline and the
hand-authored ones do, so the seam runs straight along the source boundary.

`--move <id>[,<id>...] --to <split>` moves rows between the frozen files.
It exists because `--add-new` guarded the command against test alone until
2026-09-06, so eight quota-fill rows reached train while six val rows held
their commands; repairing that means moving rows, and a frozen file should
be mutated by this tool or not at all. The move is refused if it would
leave a buffer or a command on both sides of a boundary — the same rules
the append obeys, checked against the state after the move.

What it will not do unless told to: empty the files because the corpus it
was given is empty (`--allow-empty`), drop more than `--max-drop` rows in one
run, or leave a category, source or feature bucket out of a split the
allocator requires it in. The three files are published together
(`fileset.publish`): a run killed part-way is finished by the next one, the
files it replaced are kept in `.previous/` beside them, and a second run
started meanwhile stops instead of writing over the first.

Run it last in the curation chain, after `apply_curation.py`,
`build_corpus.py --dataset all` and `select_datasets.py`:

    python scripts/refresh_splits.py            # data/combined_cases.jsonl -> data/splits/
    python scripts/refresh_splits.py --dry-run  # report only
    python scripts/refresh_splits.py --add-new train   # place newly authored rows
"""
import argparse
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fileset                                           # noqa: E402
from build_splits import coverage_report, norm_command, verify_no_leakage  # noqa: E402
from generate_data import norm_buffer, norm_instruction  # noqa: E402


def buffer_key(row):
    """`build_splits.leakage_keys`' notion of one buffer template."""
    return norm_buffer(row["buffer_before"])


def command_key(row):
    """Ditto for a gold command. Mode is part of it: keys `dd` and ex `dd`
    are different commands, and the allocator keys them apart."""
    mode = row.get("mode", "ex")
    return (mode, norm_command(row["gold_command"], mode))


def show(key):
    """A buffer or command key, printable in a refusal message."""
    if isinstance(key, tuple) and key and key[0] in ("ex", "keys"):
        return "%s: %s" % key
    return "\n".join(key) if isinstance(key, tuple) else str(key)


SPLITS = ("train", "val", "test")


def load_splits(dirpath):
    """The three frozen files as lists of rows."""
    out = {}
    for name in SPLITS:
        path = pathlib.Path(dirpath) / f"{name}.jsonl"
        with path.open(encoding="utf-8") as fh:
            out[name] = [json.loads(line) for line in fh if line.strip()]
    return out


SPLIT_ONLY = ("needs_review",)        # what a split file adds to a corpus row


def refresh(splits, corpus):
    """Rows no longer in the corpus dropped, every case field taken from the
    corpus, split-only fields kept. A field the corpus row no longer has goes
    too: the corpus is the source, so a `cursor` deleted there must not go on
    placing the cursor here. Returns (new splits, {split: (n before, dropped,
    refreshed)})."""
    out, report = {}, {}
    for name, rows in splits.items():
        kept, dropped, refreshed = [], [], []
        for row in rows:
            if row["id"] not in corpus:
                dropped.append(row["id"])
                continue
            new = corpus[row["id"]]
            # the row's own key order where it can be kept, so an unchanged row
            # is written back byte for byte
            merged = {k: (new[k] if k in new else row[k]) for k in row if k in new or k in SPLIT_ONLY}
            merged.update((k, v) for k, v in new.items() if k not in merged)
            if merged != row:
                refreshed.append(row["id"])
            kept.append(merged)
        out[name], report[name] = kept, (len(rows), dropped, refreshed)
    return out, report


def move_rows(splits, ids, corpus, to):
    """Move named rows into `to`, refusing any move that would leak.

    The check is over the state AFTER the move, so it catches both halves of
    a leak: a buffer or gold command that the moved row would put on both
    sides of a boundary, and one it would leave behind.
    """
    have = {r["id"]: name for name in splits for r in splits[name]}
    missing = [i for i in ids if i not in have]
    if missing:
        raise SystemExit("not in any split: %s" % missing)
    already = [i for i in ids if have[i] == to]
    if already:
        raise SystemExit("already in %s: %s" % (to, already))
    moved = [r for name in splits for r in splits[name] if r["id"] in ids]
    after = {name: [r for r in rows if r["id"] not in ids] for name, rows in splits.items()}
    after[to] = after[to] + [corpus.get(r["id"], r) for r in moved]
    for a in SPLITS:
        for b in SPLITS:
            if a >= b:
                continue
            for key, label in ((buffer_key, "buffer"), (command_key, "gold command")):
                shared = ({key(r) for r in after[a]} & {key(r) for r in after[b]})
                if shared:
                    raise SystemExit(
                        "refused: the move would leave %d %s(s) in both %s and %s, "
                        "e.g. %r" % (len(shared), label, a, b, show(sorted(shared)[0])))
    print("   moving %d row(s) -> %s" % (len(moved), to))
    return after


def add_new(splits, corpus, target):
    """Corpus rows in no split, appended to `target` unless their buffer, normalized
    instruction or gold command is already in a different split. Returns (splits, added, refused)."""
    placed = {r["id"] for rows in splits.values() for r in rows}
    # The guard is about the OTHER splits, not the target: a row may share a
    # command with the split it is joining -- that is what keeps a command
    # inside one split -- but never with a different one. One dict per field,
    # so a buffer is never matched against an instruction.
    guard_bufs, guard_ins, guard_cmds = {}, {}, {}
    for name in SPLITS:
        if name == target:
            continue
        for r in splits[name]:
            guard_bufs[buffer_key(r)] = name
            guard_ins[norm_instruction(r["instruction"])] = name
            guard_cmds[command_key(r)] = name
    add, refused = [], []
    for rid, row in corpus.items():
        if rid in placed:
            continue
        why = None
        if buffer_key(row) in guard_bufs:
            why = "buffer already in " + guard_bufs[buffer_key(row)]
        elif norm_instruction(row["instruction"]) in guard_ins:
            why = "instruction already in " + guard_ins[norm_instruction(row["instruction"])]
        elif command_key(row) in guard_cmds:
            why = ("gold command also appears in %s (the split rules keep a command "
                   "in one split)" % guard_cmds[command_key(row)])
        (refused if why else add).append((rid, why))
    out = dict(splits)
    out[target] = splits[target] + [corpus[rid] for rid, _ in add]
    return out, add, refused


def _indexed(splits):
    """The proposed state the way the allocator's checks take it: every row, and
    each split as positions in that list."""
    rows = [r for name in SPLITS for r in splits[name]]
    index, at = {}, 0
    for name in SPLITS:
        index[name] = list(range(at, at + len(splits[name])))
        at += len(splits[name])
    return rows, index


def leaks(splits):
    """The allocator's own verifier over the whole proposed state: every key it keeps
    inside one split (exact and near-duplicate instructions, buffer, command,
    template, paraphrase family)."""
    return verify_no_leakage(*_indexed(splits))


def coverage_gaps(splits):
    """The allocator's coverage rule over the whole proposed state: a category,
    source or feature bucket large enough to qualify has to be in all three files."""
    return coverage_report(*_indexed(splits))[2]


def write_splits(dirpath, splits):
    """The three files published as one set: staged, journaled, then moved into
    place, so a run killed part-way never leaves a row on both sides of a boundary."""
    fileset.publish(dirpath, {f"{name}.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in splits[name])
                              for name in SPLITS})


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", default=str(REPO / "data" / "combined_cases.jsonl"))
    ap.add_argument("--splits", default=str(REPO / "data" / "splits"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--add-new", choices=SPLITS, default=None,
                    help="append corpus rows that are in no split to this one")
    ap.add_argument("--move", default=None, metavar="IDS",
                    help="comma-separated ids to move between split files")
    ap.add_argument("--to", choices=SPLITS, default=None,
                    help="destination split for --move")
    ap.add_argument("--max-drop", type=int, default=50, metavar="N",
                    help="refuse a run that would drop more than N rows from the split files (default 50)")
    ap.add_argument("--allow-empty", action="store_true",
                    help="let an empty corpus empty the split files (a deliberate full reset)")
    args = ap.parse_args()
    if args.move and not args.to:
        ap.error("--move needs --to")
    if args.dry_run:
        if fileset.pending(args.splits):
            raise SystemExit("%s holds an unfinished publication: run once without --dry-run to finish it"
                             % args.splits)
        return propose(args)
    with fileset.locked(args.splits):             # one writer, from the first read to the last move
        did = fileset.recover(args.splits)
        if did:
            print("   " + did)
        return propose(args)


def propose(args):
    """Build the whole proposed state, check it, and publish it unless this is a dry run."""
    corpus = {}
    with open(args.cases, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                corpus[row["id"]] = row

    # The whole proposed state is built in memory and checked before any file
    # changes, and a dry run reports that same state.
    before = load_splits(args.splits)
    held = sum(len(rows) for rows in before.values())
    if not corpus and held and not args.allow_empty:
        raise SystemExit("refused, nothing written: %s holds no rows, and the split files hold %d. "
                         "An empty corpus is far more likely a failed build than a wish to empty them; "
                         "pass --allow-empty if it is one." % (args.cases, held))
    proposed, report = refresh(before, corpus)
    gone = sum(len(dropped) for _, dropped, _ in report.values())
    if gone > args.max_drop and not (args.allow_empty and not corpus):
        raise SystemExit("refused, nothing written: %d of the %d rows in the split files are not in %s. "
                         "Raise --max-drop to %d if they are meant to go."
                         % (gone, held, args.cases, gone))
    for name in SPLITS:
        n, dropped, refreshed = report[name]
        print(f"{name:5s} {n:5d} -> {len(proposed[name]):5d}   dropped {len(dropped):3d}"
              f"   refreshed {len(refreshed):3d}"
              + (f"  {refreshed}" if 0 < len(refreshed) <= 8 else ""))
    if args.move:
        proposed = move_rows(proposed, [i for i in args.move.split(",") if i.strip()], corpus, args.to)
    if args.add_new:
        proposed, add, refused = add_new(proposed, corpus, args.add_new)
        print(f"unplaced rows: {len(add) + len(refused)}   to {args.add_new}: {len(add)}"
              f"   refused: {len(refused)}")
        for rid, why in refused[:10]:
            print(f"   refused {rid}: {why}")
        if add and args.add_new == "test":
            print("   NOTE: these rows join the VERIFIED test slice and carry no "
                  "human verdict yet; they need a review pass.")

    bad = leaks(proposed)
    if bad:
        raise SystemExit("refused, nothing written: the result would straddle %d leakage key(s), e.g.\n   %s"
                         % (len(bad), "\n   ".join(bad[:5])))
    gaps = coverage_gaps(proposed)
    if gaps:
        raise SystemExit("refused, nothing written: the result would leave a group out of a split it has to "
                         "be in:\n   %s" % "\n   ".join(gaps[:8]))
    for name in SPLITS:
        print("%-5s %5d rows" % (name, len(proposed[name])))
    if args.dry_run:
        print("--dry-run: nothing written")
        return
    write_splits(args.splits, proposed)
    print("   wrote %s" % ", ".join(f"{n}.jsonl" for n in SPLITS))


if __name__ == "__main__":
    main()
