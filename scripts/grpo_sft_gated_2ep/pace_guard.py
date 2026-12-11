#!/usr/bin/env python3
"""The 12 h stop for the two-epoch continuations, kept from outside the trainer.

When these runs were launched, the trainer's WallClockGuard projected a run's wall clock once, when the global step
equaled 10. A run resumed at step 818 never passed step 10, so neither continuation here got that stop (found
2026-11-24, after the launch). The guard now also probes a resumed run, ten steps after its start. This watcher
makes the same kind of projection from each continuation's own resumed steps, every POLL seconds while the driver
runs:

    the time this attempt has taken (from the driver's "attempt N: --resume" status line)
    + the steps left, at this attempt's pace so far (its evaluations' seconds taken out)
    + the subset evaluations left, at their measured cost
    + the final full val

When that passes --max-hours it writes the arm's STOP file, the trainer's own pause request: the trainer finishes
its optimizer step, saves a checkpoint and exits with 3, and the driver stands down. Nothing restarts until
launch.sh is run again, which after a stop needs a higher PACE_MAX_HOURS.
It reads logs and writes only that STOP file, status lines, and its own lock and pid files.

    python scripts/grpo_sft_gated_2ep/pace_guard.py                      # the watcher; launch.sh starts it
    python scripts/grpo_sft_gated_2ep/pace_guard.py --once --dry-run     # one look, printed; nothing written
"""
import argparse
import datetime
import fcntl
import json
import os
import pathlib
import re
import time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUN = REPO / "runs" / "grpo_sft_gated_2ep_2026-11-24"
SEEDS = (42, 7)
RESUME_STEP = 818
END_STEP = 2 * RESUME_STEP
EVAL_EVERY = 50          # the trainer's --eval-every default, which the continuations run with
EVAL_S = 200.0           # one subset evaluation before this attempt has measured one (the rounds' took 191-195 s)
FINAL_S = 600.0          # the final full val, 545 rows
MAX_HOURS = 12.0         # the 12 h rule, and the trainer's own --max-hours default
MIN_STEPS = 20           # resumed steps before the pace is judged (the trainer's guard judges at 10)
POLL = 120.0
STOP_FILE = "STOP"       # scripts/train_grpo_gated.py's pause request
DRIVER = "scripts/grpo_sft_gated_2ep/run.sh"


def arm_of(seed, root=REPO):
    return root / "runs" / ("qwen3.5-4b-sft-gated-2ep-s%d" % seed)


def attempt_running(status_text, seed):
    """(attempt, its start) when the driver's newest line about x<seed> starts a continuation attempt, else None."""
    mine = [ln for ln in status_text.splitlines() if re.match(r"\S+ x%d[ :]" % seed, ln)]
    if not mine:
        return None
    m = re.match(r"(\S+) x%d attempt (\d+): --resume" % seed, mine[-1])
    if m is None:
        return None
    return int(m.group(2)), datetime.datetime.fromisoformat(m.group(1))


def progress(log_text, end_step=END_STEP):
    """(the step the newest attempt resumed from, its newest step), from the trainer's log; None before both."""
    resumes = list(re.finditer(r"resuming from checkpoint-(\d+)", log_text))
    if not resumes:
        return None
    steps = re.findall(r"(\d+)/%d \[" % end_step, log_text[resumes[-1].end():])
    if not steps:
        return None
    return int(resumes[-1].group(1)), int(steps[-1])


def evals_since(rows, resumed_from):
    """How many subset evaluations this attempt has made, and their seconds."""
    mine = [r for r in rows if r.get("step", 0) > resumed_from]
    return len(mine), sum(float(r.get("eval_seconds", 0.0)) for r in mine)


def projection(elapsed, resumed_from, step, n_evals, eval_seconds, end_step=END_STEP, eval_every=EVAL_EVERY,
               eval_s=EVAL_S, final_s=FINAL_S):
    """(seconds this attempt takes in all, its seconds per step so far, subset evaluations left)."""
    per_step = max(elapsed - eval_seconds, 0.0) / (step - resumed_from)
    each = eval_seconds / n_evals if n_evals else eval_s
    left = sum(1 for k in range(step + 1, end_step + 1) if k % eval_every == 0 or k == end_step)
    return elapsed + (end_step - step) * per_step + left * each + final_s, per_step, left


def read_rows(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue                     # a row being written
    return rows


def look(seed, status_text, now, root=REPO, max_hours=MAX_HOURS, min_steps=MIN_STEPS):
    """One look at one continuation: None while there is nothing to judge, else what the projection says."""
    arm = arm_of(seed, root)
    if (arm / "grpo_val.json").exists() or (arm / STOP_FILE).exists():
        return None
    run = attempt_running(status_text, seed)
    if run is None or not (arm / "train.log").exists():
        return None
    prog = progress((arm / "train.log").read_text(encoding="utf-8", errors="replace"))
    if prog is None or prog[1] - prog[0] < min_steps:
        return None
    n, secs = evals_since(read_rows(arm / "eval_history.jsonl"), prog[0])
    elapsed = (now - run[1]).total_seconds()
    total, per_step, left = projection(elapsed, prog[0], prog[1], n, secs)
    return {"seed": seed, "attempt": run[0], "arm": arm, "resumed_from": prog[0], "step": prog[1],
            "done": prog[1] - prog[0], "per_step": per_step, "evals": n, "eval_seconds": secs, "left": left,
            "hours": total / 3600, "stop": total > max_hours * 3600}


def say(line, run, dry_run):
    stamped = "%s %s" % (datetime.datetime.now().astimezone().isoformat(timespec="seconds"), line)
    print(stamped, flush=True)
    if not dry_run:
        with open(run / "status.txt", "a", encoding="utf-8") as fh:
            fh.write(stamped + "\n")


def act(v, run, reported, stopped, max_hours, dry_run=False):
    """A pace line once per attempt; the STOP file, and a line saying so, once, when the projection is over."""
    key = (v["seed"], v["attempt"])
    if key not in reported:
        reported.add(key)
        each = " at %.0f s" % (v["eval_seconds"] / v["evals"]) if v["evals"] else ""
        say("pace guard: x%d attempt %d: %.1f s/step over %d resumed steps (%d evaluation%s%s) -> %.1f h projected "
            "for this continuation; the stop is at %.1f h" % (v["seed"], v["attempt"], v["per_step"], v["done"],
                                                              v["evals"], "" if v["evals"] == 1 else "s", each,
                                                              v["hours"], max_hours), run, dry_run)
    if v["stop"] and key not in stopped:
        stopped.add(key)
        if not dry_run:
            (v["arm"] / STOP_FILE).touch()
        say("pace guard: x%d attempt %d at step %d: %.1f h projected, over %.1f h: STOP written; "
            "the trainer saves a checkpoint and the driver stands down. To go on, give it more hours "
            "(PACE_MAX_HOURS=<hours> bash scripts/grpo_sft_gated_2ep/launch.sh)"
            % (v["seed"], v["attempt"], v["step"], v["hours"], max_hours), run, dry_run)


def driver_running(run=RUN):
    """The driver's pid is alive and is the driver: read, never by taking its lock."""
    try:
        pid = int((run / "driver.pid").read_text(encoding="utf-8").strip())
        cmd = pathlib.Path("/proc/%d/cmdline" % pid).read_bytes()
    except (OSError, ValueError):
        return False
    return DRIVER.encode() in cmd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--once", action="store_true", help="one look, then exit")
    ap.add_argument("--dry-run", action="store_true", help="print only: no STOP file, no status line")
    ap.add_argument("--max-hours", type=float, default=MAX_HOURS)
    ap.add_argument("--poll", type=float, default=POLL)
    args = ap.parse_args(argv)
    if not args.once:
        lock = open(RUN / "pace_guard.lock", "a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another pace guard is running; nothing to do")
            return 0
        (RUN / "pace_guard.pid").write_text("%d\n" % os.getpid(), encoding="utf-8")
        for _ in range(30):              # launch.sh starts this just after the driver
            if driver_running():
                break
            time.sleep(2)
        else:
            print("no driver running; nothing to watch")
            return 0
        say("pace guard: watching the continuations (pid %d); a continuation projected over %.1f h gets its STOP "
            "file" % (os.getpid(), args.max_hours), RUN, args.dry_run)
    reported, stopped = set(), set()
    while True:
        status = (RUN / "status.txt").read_text(encoding="utf-8", errors="replace") \
            if (RUN / "status.txt").exists() else ""
        now = datetime.datetime.now(datetime.timezone.utc)
        for seed in SEEDS:
            v = look(seed, status, now, max_hours=args.max_hours)
            if v is not None:
                act(v, RUN, reported, stopped, args.max_hours, args.dry_run)
        if args.once:
            return 0
        time.sleep(args.poll)
        if not driver_running():
            print("the driver has exited; so does the pace guard", flush=True)
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
