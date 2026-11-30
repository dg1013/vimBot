#!/usr/bin/env python3
"""The mechanical gate between the penalty check and the real rounds (CPU). It
reads a finished trainer folder and passes only if the penalty demonstrably
reached the loss, and nothing else moved:

  1. the recipe file names the penalty and the discount with the expected values;
  2. in every logged generation batch, every prompt group has G completions and
     every reward is the reward for its state, a match divided by k**alpha
     for its own group (alpha 0: undivided). The penalty must not change a reward;
  3. the advantage logged for each completion is
         (reward - group mean) / (batch std + 1e-4)
     plus, in a group with no match and nowhere else,
         min(0, rho * (group mean - batch mean) / (batch std + 1e-4)),
     recomputed here from the logged rewards and states, and the logged `penalty`
     column is that second term;
  4. at least one group with no match was penalized, so the penalty was
     exercised and not merely configured;
  5. the folder holds the full-val summary, so the trainer's whole path ran.

    python scripts/grpo_penalty/gate.py runs/grpo_penalty_2026-11-11/check \\
        --strength 0.5 --alpha 0 --out runs/grpo_penalty_2026-11-11/gate.json

Exit 0 on a pass, 1 on a fail; the JSON says which checks failed and why.
"""
import argparse
import collections
import glob
import json
import pathlib
import statistics
import sys

STD_EPS = 1e-4          # TRL adds this to the batch standard deviation
REWARD_TOL = 1e-6
ADVANTAGE_TOL = 1e-3


def recipe(config):
    """(match, valid_wrong, bonus, alpha, G, strength) from a train_config.json."""
    r = config["reward"]
    bonus = float(str(r["brevity_bonus"]).split("*")[0])
    alpha = (r.get("match_discount") or {}).get("alpha")
    strength = (config.get("wrong_penalty") or {}).get("strength")
    return float(r["match"]), float(r["valid_wrong"]), bonus, alpha, int(config["grpo"]["num_generations"]), strength


def check_batch(rows, g, strength, alpha=0.0, match=1.0, valid_wrong=0.1, bonus=0.2):
    """One logged generation batch (dicts with prompt, state, executor_reward,
    advantage and, with a penalty, penalty) -> (problems, stats)."""
    problems = []
    stats = collections.Counter()
    groups = collections.OrderedDict()
    for row in rows:
        groups.setdefault(row["prompt"], []).append(row)
    rewards = [row["executor_reward"] for row in rows]
    mean = statistics.fmean(rewards)
    sd = (statistics.stdev(rewards) if len(rewards) > 1 else 0.0) + STD_EPS
    for members in groups.values():
        stats["groups"] += 1
        if len(members) != g:
            problems.append("a prompt group has %d completions, not %d" % (len(members), g))
            continue
        k = sum(1 for row in members if row["state"] == "match")
        group_mean = statistics.fmean(row["executor_reward"] for row in members)
        shift = min(0.0, strength * (group_mean - mean) / sd) if k == 0 else 0.0
        if k == 0:
            stats["groups_with_no_match"] += 1
            if shift < -1e-9:
                stats["groups_penalized"] += 1
        for row in members:
            r, state = row["executor_reward"], row["state"]
            stats["completions"] += 1
            if state == "match":
                lo, hi = match / k ** alpha, (match + bonus) / k ** alpha
                if not (lo - REWARD_TOL <= r <= hi + REWARD_TOL):
                    problems.append("a match among %d was paid %.6f, outside [%.6f, %.6f]" % (k, r, lo, hi))
            else:
                want = valid_wrong if state == "valid_wrong" else 0.0
                if abs(r - want) > REWARD_TOL:
                    problems.append("a %s completion was paid %.6f, not %.6f" % (state, r, want))
            want = (r - group_mean) / sd + shift
            if row.get("advantage") is None or abs(row["advantage"] - want) > ADVANTAGE_TOL:
                problems.append("advantage %s logged where the rule gives %.4f (shift %.4f, %d matches in the group)"
                                % (row.get("advantage"), want, shift, k))
            else:
                stats["advantages_reproduced"] += 1
            if strength > 0:
                logged = row.get("penalty")
                if logged is None or abs(logged - shift) > ADVANTAGE_TOL:
                    problems.append("penalty column %s where the rule gives %.4f" % (logged, shift))
                elif shift < -1e-9:
                    stats["completions_penalized"] += 1
    return problems, stats


def read_batches(folder):
    """{step: rows} from the folder's completions/*.parquet."""
    import pyarrow.parquet as pq
    batches = collections.defaultdict(list)
    for path in sorted(glob.glob(str(pathlib.Path(folder) / "completions" / "*.parquet"))):
        for row in pq.read_table(path).to_pylist():
            batches[row["step"]].append(row)
    return batches


def judge(folder, strength, alpha):
    folder = pathlib.Path(folder)
    out = {"folder": str(folder), "strength": strength, "alpha": alpha, "checks": {}, "problems": []}
    cfg_path = folder / "train_config.json"
    if not cfg_path.exists():
        out["checks"]["recipe"] = False
        out["problems"].append("no train_config.json in %s" % folder)
        out["pass"] = False
        return out
    match, valid_wrong, bonus, cfg_alpha, g, cfg_strength = recipe(json.loads(cfg_path.read_text(encoding="utf-8")))
    out["checks"]["recipe"] = (cfg_strength is not None and abs(cfg_strength - strength) < 1e-12
                               and cfg_alpha is not None and abs(cfg_alpha - alpha) < 1e-12)
    if not out["checks"]["recipe"]:
        out["problems"].append("the recipe file says strength %r and alpha %r, expected %r and %r"
                               % (cfg_strength, cfg_alpha, strength, alpha))
    batches = read_batches(folder)
    stats = collections.Counter()
    problems = []
    for step in sorted(batches):
        p, s = check_batch(batches[step], g, strength, alpha, match, valid_wrong, bonus)
        problems += ["step %s: %s" % (step, x) for x in p]
        stats.update(s)
        stats["batches"] += 1
    out["stats"] = dict(stats)
    out["checks"]["batches_logged"] = stats["batches"] > 0
    out["checks"]["rewards_and_advantages"] = stats["batches"] > 0 and not problems
    out["checks"]["penalty_exercised"] = stats["groups_penalized"] > 0 and stats["completions_penalized"] > 0
    out["checks"]["full_path_ran"] = (folder / "grpo_val.json").exists()
    if not out["checks"]["batches_logged"]:
        out["problems"].append("no logged generation batch under %s/completions" % folder)
    if not out["checks"]["penalty_exercised"]:
        out["problems"].append("no prompt group with no match was penalized in the logged batches")
    if not out["checks"]["full_path_ran"]:
        out["problems"].append("no grpo_val.json: the trainer did not reach its final evaluation")
    out["problems"] += problems[:20]
    out["pass"] = all(out["checks"].values())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder")
    ap.add_argument("--strength", type=float, required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    result = judge(args.folder, args.strength, args.alpha)
    pathlib.Path(args.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1), flush=True)
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
