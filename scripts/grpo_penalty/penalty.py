#!/usr/bin/env python3
"""The wrong-answer penalty: what a prompt group with no right answer is
taught. Stdlib only, no model, no executor.

GRPO measures every sample against the mean of its own prompt group. A group
with no right answer therefore teaches nothing: its 8 samples are about
equally bad, their advantages are about zero, and nothing tells the policy to
move off them. Measured on the served adapter's train samples (2026-11-11),
14.4% of prompt groups have no right answer, and in 23% of those all 8 samples
give one and the same wrong result.

The penalty gives those samples a baseline they can fall short of: the batch.
For a group with no match,

    shift = rho * (group mean reward - batch mean reward) / (batch std + 1e-4)

is added to the advantage of each of its samples, in the units TRL's
`scale_rewards="batch"` already uses. The shift is never positive: when every
group of a batch is wrong, the less wrong ones are left alone rather than
pushed up. Groups with a right answer are untouched, so a solved prompt is
sharpened no more than before.

What it does: the policy lowers the probability of each sampled wrong answer
on that prompt, and the mass goes wherever the policy's own prior puts it.
That is the negative reinforcement of Zhu et al. 2025, which GRPO's group
baseline cancels exactly where no sample is right.

What it risks: a push down lands on every token of a wrong answer, the end of
turn included, so a policy pushed too hard can lose its format. Hence `rho`
(the run uses 0.5: about a tenth of a round's squared advantage on the control
rounds' logged batches, against about a third at 1.0), and `collapsed()`, the
rule by which a round stops itself.
"""
import math
import statistics

STD_EPS = 1e-4          # what TRL adds to the batch's standard deviation


def penalty_shifts(ids, states, rewards, group_size, strength, eps=STD_EPS):
    """(shifts, stats): one shift per completion, to be ADDED to its advantage.

    `ids`, `states` and `rewards` are aligned, one entry per completion, in
    TRL's order: consecutive runs of `group_size` completions are one prompt's
    samples. A run whose ids differ raises, as does a batch that is not whole
    groups. A group with no "match" state gets
    min(0, strength * (group mean - batch mean) / (batch std + eps)) for each
    of its samples; every other completion gets 0.0.
    """
    if not (isinstance(strength, (int, float)) and math.isfinite(strength)) or strength < 0:
        raise ValueError("strength must be a finite number, 0 or more; got %r" % (strength,))
    n = len(rewards)
    if not (len(ids) == len(states) == n):
        raise ValueError("ids, states and rewards must be aligned (%d, %d, %d)" % (len(ids), len(states), n))
    if group_size <= 0 or n % group_size:
        raise ValueError("%d completions are not whole groups of %d" % (n, group_size))
    mean = statistics.fmean(rewards) if n else 0.0
    std = statistics.stdev(rewards) if n > 1 else 0.0
    shifts = [0.0] * n
    groups = penalized = 0
    for start in range(0, n, group_size):
        members = range(start, start + group_size)
        if len({ids[i] for i in members}) != 1:
            raise ValueError("completions %d to %d are not one prompt's samples" % (start, start + group_size - 1))
        groups += 1
        if any(states[i] == "match" for i in members):
            continue
        group_mean = statistics.fmean(rewards[i] for i in members)
        shift = min(0.0, strength * (group_mean - mean) / (std + eps))
        if shift < 0:
            penalized += 1
            for i in members:
                shifts[i] = shift
    moved = [s for s in shifts if s < 0]
    return shifts, {"groups": groups, "penalized_groups": penalized,
                    "mean_shift": statistics.fmean(moved) if moved else 0.0,
                    "batch_mean": mean, "batch_std": std}


def collapsed(history, drop, evals):
    """Has the single answer fallen and stayed down? `history` is the trainer's
    evaluation rows ({"step", "exec_match_pct"}, in order). True when the last
    `evals` evaluations after step 0 are all at least `drop` points below the
    step-0 value. False while that cannot be judged (no step 0, too few
    evaluations, or drop <= 0)."""
    if drop <= 0 or evals <= 0:
        return False
    start = next((e["exec_match_pct"] for e in history if e["step"] == 0), None)
    later = [e["exec_match_pct"] for e in history if e["step"] > 0]
    if start is None or len(later) < evals:
        return False
    return all(v <= start - drop for v in later[-evals:])
