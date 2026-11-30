#!/usr/bin/env python3
"""The mechanical gate between the check and the real rounds (CPU). It reads a
finished trainer folder and passes only if the discount demonstrably reached
the loss:

  1. the recipe file names the discount with the expected alpha;
  2. in every logged generation batch, every prompt group has G completions and
     every reward is the reward for its state, a match divided by k**alpha
     with k counted from the logged states of its own group;
  3. the advantage TRL logged for each completion is that reward's:
     (reward - group mean) / (batch standard deviation + 1e-4), the formula of
     `scale_rewards="batch"`, so the discounted rewards are what was trained on;
  4. at least one group with two or more matches was seen, so the discount was
     exercised and not merely configured;
  5. the folder holds the full-val summary, so the trainer's whole path ran.

    python scripts/grpo_discount/gate.py runs/grpo_discount_2026-11-11/check \\
        --alpha 0.5 --out runs/grpo_discount_2026-11-11/gate.json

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


def reward_spec(config):
    """(match, valid_wrong, bonus, alpha, G) from a train_config.json."""
    r = config["reward"]
    bonus = float(str(r["brevity_bonus"]).split("*")[0])
    alpha = (r.get("match_discount") or {}).get("alpha")
    return float(r["match"]), float(r["valid_wrong"]), bonus, alpha, int(config["grpo"]["num_generations"])


def check_batch(rows, g, alpha, match=1.0, valid_wrong=0.1, bonus=0.2):
    """One logged generation batch (dicts with prompt, state, executor_reward,
    advantage) -> (problems, stats). Groups are the completions of one prompt."""
    problems = []
    stats = collections.Counter()
    groups = collections.OrderedDict()
    for row in rows:
        groups.setdefault(row["prompt"], []).append(row)
    rewards = [row["executor_reward"] for row in rows]
    sd = (statistics.stdev(rewards) + STD_EPS) if len(rewards) > 1 else None
    for members in groups.values():
        stats["groups"] += 1
        if len(members) != g:
            problems.append("a prompt group has %d completions, not %d" % (len(members), g))
            continue
        k = sum(1 for row in members if row["state"] == "match")
        mean = statistics.fmean(row["executor_reward"] for row in members)
        if k >= 2:
            stats["groups_with_2plus_matches"] += 1
        for row in members:
            r, state = row["executor_reward"], row["state"]
            stats["completions"] += 1
            if state == "match":
                lo, hi = match / k ** alpha, (match + bonus) / k ** alpha
                if not (lo - REWARD_TOL <= r <= hi + REWARD_TOL):
                    problems.append("a match among %d was paid %.6f, outside [%.6f, %.6f]" % (k, r, lo, hi))
                elif alpha > 0 and k >= 2 and r < match - REWARD_TOL:
                    stats["matches_seen_discounted"] += 1
            else:
                want = valid_wrong if state == "valid_wrong" else 0.0
                if abs(r - want) > REWARD_TOL:
                    problems.append("a %s completion was paid %.6f, not %.6f" % (state, r, want))
            if sd is not None and row.get("advantage") is not None:
                want = (r - mean) / sd
                if abs(row["advantage"] - want) > ADVANTAGE_TOL:
                    problems.append("advantage %.4f logged where the reward gives %.4f" % (row["advantage"], want))
                else:
                    stats["advantages_reproduced"] += 1
    return problems, stats


def read_batches(folder):
    """{step: rows} from the folder's completions/*.parquet."""
    import pyarrow.parquet as pq
    batches = collections.defaultdict(list)
    for path in sorted(glob.glob(str(pathlib.Path(folder) / "completions" / "*.parquet"))):
        for row in pq.read_table(path).to_pylist():
            batches[row["step"]].append(row)
    return batches


def judge(folder, alpha):
    folder = pathlib.Path(folder)
    out = {"folder": str(folder), "alpha": alpha, "checks": {}, "problems": []}
    cfg_path = folder / "train_config.json"
    if not cfg_path.exists():
        out["checks"]["recipe"] = False
        out["problems"].append("no train_config.json in %s" % folder)
        out["pass"] = False
        return out
    match, valid_wrong, bonus, cfg_alpha, g = reward_spec(json.loads(cfg_path.read_text(encoding="utf-8")))
    out["checks"]["recipe"] = cfg_alpha is not None and abs(cfg_alpha - alpha) < 1e-12
    if not out["checks"]["recipe"]:
        out["problems"].append("the recipe file says alpha %r, expected %r" % (cfg_alpha, alpha))
    batches = read_batches(folder)
    stats = collections.Counter()
    problems = []
    for step in sorted(batches):
        p, s = check_batch(batches[step], g, alpha, match, valid_wrong, bonus)
        problems += ["step %s: %s" % (step, x) for x in p]
        stats.update(s)
        stats["batches"] += 1
    out["stats"] = dict(stats)
    out["checks"]["batches_logged"] = stats["batches"] > 0
    out["checks"]["rewards_and_advantages"] = stats["batches"] > 0 and not problems
    out["checks"]["advantages_checked"] = stats["advantages_reproduced"] > 0
    out["checks"]["discount_exercised"] = stats["matches_seen_discounted"] > 0
    out["checks"]["full_path_ran"] = (folder / "grpo_val.json").exists()
    if not out["checks"]["batches_logged"]:
        out["problems"].append("no logged generation batch under %s/completions" % folder)
    if not out["checks"]["discount_exercised"]:
        out["problems"].append("no group with two or more matches was paid a discounted reward")
    if not out["checks"]["full_path_ran"]:
        out["problems"].append("no grpo_val.json: the trainer did not reach its final evaluation")
    out["problems"] += problems[:20]
    out["pass"] = all(out["checks"].values())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder")
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    result = judge(args.folder, args.alpha)
    pathlib.Path(args.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1), flush=True)
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
