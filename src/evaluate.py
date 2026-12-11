"""Evaluation harness for vimBot.

Scores predicted vim commands by EXECUTION, not string match: a prediction
is correct iff running it in headless vim transforms buffer_before into
buffer_after. This automatically credits semantically equivalent commands
(`:%s/a/b/g` vs `ggVG` + substitution, `dd` vs `:1d`, ...), which exact-match
metrics get wrong.

Usage:
    # Self-check: run every case's gold command (should be ~100%)
    python3 src/evaluate.py --cases data/seed_cases.jsonl

    # Score model predictions
    python3 src/evaluate.py --cases data/seed_cases.jsonl \
                            --predictions runs/model_preds.jsonl

    # ... and keep what vim actually did, one row per case
    python3 src/evaluate.py --cases data/splits/test.jsonl \
                            --predictions runs/qwen3.5-4b/preds_test.jsonl \
                            --exec-log runs/qwen3.5-4b/exec_test.jsonl

Case schema (JSONL (JSON Lines), one object per line):
    id             str
    category       str   e.g. "substitute", "keys-textobj", "global"
    instruction    str   natural-language request (model input)
    mode           "ex" | "keys"
    buffer_before  str
    gold_command   str
    buffer_after   str   expected buffer after execution
    cursor         [line, col]  optional, default [1, 1]

Prediction schema (JSONL):
    id        str   must match a case id
    command   str
    mode      "ex" | "keys"   optional, defaults to the case's mode

Metrics:
    valid       command executed without error (ex mode: no vim error;
                keys mode: best-effort, process exit only)
    exec_match  buffer_after matches expected (the metric that matters)

Execution log (JSONL, one row per case, in case order) -- `--exec-log`, or
`write_exec_log` for callers that already hold a `score()` result:
    id             str   the case
    category       str   copied from the case, so the log slices alone
    command        str | None    what was run (None = no prediction)
    mode           "ex" | "keys"
    valid, match   bool  the two verdicts
    timeout        bool
    return_code    int | None    vim's exit status
    error          str   "E486"-style code, "TIMEOUT", or "" -- what to
                         cluster failures by
    stderr         str   vim's complaint, stripped
    buffer_after   str | None    what the command actually produced
    blocked        str   present only when src/scope.py refused the command

Scoring is the only place that knows these; without the log they are printed
and lost, and every consumer has to re-run the whole split through vim to get
them back.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict

from executor import VIM_BIN, run_vim


def _norm(text: str | None) -> list[str] | None:
    """Compare buffers as line lists, ignoring one trailing newline."""
    if text is None:
        return None
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


# vim reports failures as "E486: Pattern not found"; the code is the stable
# part (the message is localized and carries the offending text), so it is
# what failure clustering groups by.
_VIM_ERROR = re.compile(r"\bE\d{1,4}\b")


def vim_error_code(stderr: str | None, timed_out: bool = False) -> str:
    """The E-code in vim's stderr, "TIMEOUT", or "" if it did not complain."""
    if timed_out:
        return "TIMEOUT"
    m = _VIM_ERROR.search(stderr or "")
    return m.group(0) if m else ""


# The journal a set of files leaves beside itself from the first move into place to the
# last, when the files only make sense together (the three split files, written by
# scripts/fileset.py).
UNFINISHED_SET = ".publish.json"


def load_jsonl(path: str) -> list[dict]:
    """The rows of a JSONL file. Stops if the file's folder is part-way through being
    replaced as a set: read then, one file of the new set can sit beside another of the
    old one, and a row that is moving from test to train is in both."""
    journal = os.path.join(os.path.dirname(os.path.abspath(path)), UNFINISHED_SET)
    if os.path.exists(journal):
        sys.exit(f"{path}: the files in this folder are part-way through being replaced "
                 f"({journal}). The tool that was writing them finishes the job when it is "
                 "run again; for data/splits that is scripts/refresh_splits.py.")
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                sys.exit(f"{path}:{lineno}: bad JSON ({exc})")
    return rows


def _identity(path: str) -> tuple | None:
    """What changes when a file is replaced or rewritten: its inode, size and mtime."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def load_jsonl_set(*paths: str, attempts: int = 5) -> list[list[dict]]:
    """The rows of files that only make sense together, such as train and val, read as
    one version of the set. `load_jsonl` checks each file as it opens it, not the pair: a
    set published in full between two reads gives the old train file beside the new val
    file, and a row that moved from one to the other is in both. So each file's identity
    is taken before and after the reads, and the reads are repeated while any file
    changed under them."""
    for _ in range(attempts):
        before = [_identity(p) for p in paths]
        rows = [load_jsonl(p) for p in paths]
        if [_identity(p) for p in paths] == before:
            return rows
    sys.exit(f"{', '.join(paths)} kept changing while being read ({attempts} attempts); "
             "run again once whatever is replacing them has finished.")


def duplicate_ids(rows: list[dict]) -> list[str]:
    """The ids more than one row carries, each once, in the order first repeated."""
    seen: set = set()
    twice: list[str] = []
    for row in rows:
        rid = row["id"]
        if rid in seen and rid not in twice:
            twice.append(rid)
        seen.add(rid)
    return twice


def _named(ids: list[str], limit: int = 5) -> str:
    return ", ".join(map(repr, ids[:limit])) + (" and %d more" % (len(ids) - limit) if len(ids) > limit else "")


def score(cases: list[dict], preds: dict[str, dict] | None = None,
          timeout: float = 5.0, vim_bin: str = VIM_BIN) -> dict:
    """Run every case through the sandbox and compare buffers.

    `preds` is None for the gold self-check (each case runs its own
    gold_command) or a {id: {command, mode?}} map for scoring a model. In
    predictions mode a case with NO prediction is a failure -- not valid,
    not matched -- never a silent fall-through to the gold command. That
    fall-through was a bug until 2026-09-05: a model that failed to parse on
    every row would have scored 100%.

    Returns n, n_valid, n_match, per_cat {category: [n, valid, match]},
    failures [(id, command, result)], and per_case {id: {...}} -- the last
    carrying the verdicts AND what vim did (return code, error code, stderr,
    the buffer it produced), so a caller can persist the run rather than
    re-executing the split to recover it. See `write_exec_log`.

    Case ids must be unique, and a repeated one raises ValueError before
    anything runs. The totals count rows and the verdicts are kept by id, so
    two rows sharing an id, one right and one wrong, scored 1 of 2 in the
    totals while the per-case record, and the execution log written from it,
    held the second row's verdict twice: 0 of 2.
    """
    twice = duplicate_ids(cases)
    if twice:
        raise ValueError("%d case id%s on more than one row (%s): verdicts are kept by id, so the "
                         "totals and the per-case record would disagree"
                         % (len(twice), "" if len(twice) == 1 else "s", _named(twice)))
    n_valid = n_match = 0
    per_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # n, valid, match
    failures: list[tuple[str, str | None, dict]] = []
    per_case: dict[str, dict] = {}

    for case in cases:
        if preds is None:
            command, mode = case["gold_command"], case.get("mode", "ex")
        else:
            pred = preds.get(case["id"])
            command = pred.get("command") if pred else None
            mode = (pred or {}).get("mode", case.get("mode", "ex"))
        cursor = tuple(case.get("cursor", [1, 1]))

        if command is None:
            result = {"was_valid": False, "buffer_after": None,
                      "return_code": None, "timeout": False,
                      "stderr": "no prediction"}
        else:
            result = run_vim(case["buffer_before"], command, mode=mode,
                             cursor=cursor, timeout=timeout, vim_bin=vim_bin)
        match = bool(
            result["buffer_after"] is not None
            and _norm(result["buffer_after"]) == _norm(case["buffer_after"])
        )
        # An ex command vim reported an error for never matches, even when the
        # buffer it left happens to be the expected one: that is not what the
        # command does for a user, and a reward loop would learn the error.
        if mode == "ex" and not result["was_valid"]:
            match = False
        # In keys mode `was_valid` is weak evidence; fold match into it for
        # reporting so the headline numbers stay honest.
        valid = bool(result["was_valid"] or match)

        n_valid += valid
        n_match += match
        cat = case.get("category", "misc")
        per_cat[cat][0] += 1
        per_cat[cat][1] += valid
        per_cat[cat][2] += match
        entry = {"command": command, "mode": mode,
                 "valid": valid, "match": match,
                 "timeout": bool(result["timeout"]),
                 "return_code": result["return_code"],
                 "error": vim_error_code(result["stderr"], result["timeout"]),
                 "stderr": (result["stderr"] or "").strip(),
                 "buffer_after": result["buffer_after"]}
        if "blocked" in result:      # the scope screen refused it before vim
            entry["blocked"] = result["blocked"]
        per_case[case["id"]] = entry
        if not match:
            failures.append((case["id"], command, result))

    return {"n": len(cases), "n_valid": n_valid, "n_match": n_match,
            "per_cat": dict(per_cat), "failures": failures,
            "per_case": per_case}


def write_exec_log(path: str, cases: list[dict], scored: dict) -> int:
    """Write one execution record per case, in case order. Returns the count.

    Callers that already scored a split (scripts/baseline.py,
    scripts/train_sft.py) get the per-case audit trail for free -- the runs
    happened, this only keeps them. Rows join to `completions_<split>.jsonl`
    on `id`, and to the split file on `id`, so the three artifacts together
    describe a run without any vim re-execution.
    """
    per_case = scored["per_case"]
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for case in cases:
            entry = per_case.get(case["id"])
            if entry is None:        # case not scored; nothing to record
                continue
            rec = {"id": case["id"], "category": case.get("category", "misc")}
            rec.update(entry)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", default="data/seed_cases.jsonl")
    ap.add_argument("--predictions", default=None,
                    help="JSONL of model predictions; omit for gold self-check")
    ap.add_argument("--vim", default=VIM_BIN, help="vim binary to use")
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--exec-log", default=None,
                    help="JSONL to write one execution record per case into")
    ap.add_argument("--show-failures", action="store_true", default=True)
    args = ap.parse_args()

    cases = load_jsonl(args.cases)
    if not cases:
        # 0 of 0 would otherwise read as every case matching, and exit 0
        sys.exit(f"{args.cases}: no cases, so nothing was checked; an empty case file is not a pass.")
    twice = duplicate_ids(cases)
    if twice:
        sys.exit(f"{args.cases}: {len(twice)} id(s) on more than one row ({_named(twice)}). "
                 "Verdicts are kept by id, so nothing was scored.")
    preds: dict[str, dict] | None = None
    if args.predictions:
        answers = load_jsonl(args.predictions)
        twice = duplicate_ids(answers)
        if twice:
            sys.exit(f"{args.predictions}: {len(twice)} id(s) answered more than once ({_named(twice)}). "
                     "Which answer to score is not stated, so nothing was scored.")
        preds = {p["id"]: p for p in answers}

    r = score(cases, preds, timeout=args.timeout, vim_bin=args.vim)
    n, n_valid, n_match = r["n"], r["n_valid"], r["n_match"]
    per_cat, failures = r["per_cat"], r["failures"]

    if args.exec_log:
        written = write_exec_log(args.exec_log, cases, r)
        print(f"exec log: {written} rows -> {args.exec_log}", file=sys.stderr)

    src = "predictions" if args.predictions else "gold self-check"
    print(f"vimBot eval ({src}): {n} cases")
    print(f"  valid       {n_valid}/{n}")
    print(f"  exec_match  {n_match}/{n}")
    print()
    print(f"  {'category':<16} {'n':>3} {'valid':>6} {'match':>6}")
    for cat in sorted(per_cat):
        t, v, m = per_cat[cat]
        print(f"  {cat:<16} {t:>3} {v:>6} {m:>6}")

    if failures and args.show_failures:
        print("\nfailures:")
        for cid, command, result in failures:
            if command is None:
                flag = "NO PREDICTION"
            elif result["timeout"]:
                flag = "TIMEOUT"
            else:
                flag = f"rc={result['return_code']}"
            print(f"  {cid}: {command!r} [{flag}]")
            if result["buffer_after"] is not None:
                got = _norm(result["buffer_after"])
                print(f"    got: {got!r}")

    sys.exit(0 if n_match == n else 1)


if __name__ == "__main__":
    main()
