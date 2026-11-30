#!/usr/bin/env python3
"""The right-answer discount: a reward transformation over one generation batch.
Stdlib only, no model, no executor.

The reward pays every exec-match the same, however many of a prompt's G
samples match. Measured on the logged rounds (2026-11-11), about half of a
round's squared advantage then sits on prompts the policy already solves 5 to
7 times in 8, and a round sharpens right and wrong answers alike: sample
agreement on a wrong result rose with it.

The discount pays a match less the more matches its prompt group holds:

    reward(match) = r / k**alpha        k = matches among the prompt's samples

A lone right answer keeps its whole reward; eight right answers share it. The
rest of the reward table (valid but wrong, invalid, parse failure, truncation) is
untouched, and so is the brevity bonus inside r.

What it does to the gradient. With rewards centred on the group mean, a group
of G samples with k matches, each worth m, carries a squared advantage of

    m**2 * k * (G - k) / G                 undiscounted (the "fuel")
    m**2 * k**(1 - 2 * alpha) * (G - k) / G    discounted

so alpha = 0.5 gives m**2 * (G - k) / G: largest where a right answer is rare,
smallest where the group is nearly unanimous. Inside a group the push toward
each right answer and the push away from each wrong one both shrink as k
grows, so a further copy of an answer the group already holds is worth less.

What it cannot do. Every match still outscores every non-match (checked on
every call against `floor`, the valid-but-wrong reward), so no wrong answer is
ever preferred to a right one and the best policy under the discounted reward
still answers correctly. The gold command is never read: k comes from the
executor's verdicts alone.
"""
import math


def discount_rewards(ids, states, rewards, alpha, floor=0.1):
    """The batch's rewards with every match divided by k**alpha, k being the
    number of matches that share its id (one prompt group). `ids`, `states`
    and `rewards` are aligned, one entry per completion. alpha = 0 returns the
    rewards unchanged. Raises if a discounted match would no longer outscore
    `floor`: with that many samples per prompt the discount is too steep."""
    if not (isinstance(alpha, (int, float)) and math.isfinite(alpha)) or alpha < 0:
        raise ValueError("alpha must be a finite number, 0 or more; got %r" % (alpha,))
    if not (len(ids) == len(states) == len(rewards)):
        raise ValueError("ids, states and rewards must be aligned (%d, %d, %d)"
                         % (len(ids), len(states), len(rewards)))
    if alpha == 0:
        return list(rewards)
    matches = {}
    for cid, state in zip(ids, states):
        if state == "match":
            matches[cid] = matches.get(cid, 0) + 1
    out = []
    for cid, state, reward in zip(ids, states, rewards):
        if state == "match":
            reward = reward / matches[cid] ** alpha
            if reward <= floor:
                raise ValueError(
                    "a match among %d in its group would be paid %.4f, no more than a wrong answer "
                    "(%.4f): alpha %.3g is too steep for this group size" % (matches[cid], reward, floor, alpha))
        out.append(reward)
    return out


def group_mass(k, g, alpha, match=1.0):
    """The squared centred reward of a group of g samples with k matches worth
    `match` each before the discount and nothing for the rest: the closed form
    in the module docstring. Used by the tests and the README's table."""
    if not 0 <= k <= g or g <= 0:
        raise ValueError("need 0 <= k <= g and g > 0")
    if k == 0:
        return 0.0
    return match ** 2 * k ** (1 - 2 * alpha) * (g - k) / g
