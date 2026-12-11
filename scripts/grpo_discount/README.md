# RL with a discount for answers the model already gets right

Two rounds of reinforcement learning (RL) took the 4B from 207 solved test
tasks to 233. Later rounds stopped helping. This experiment tests one
explanation: the reward spends most of its gradient on prompts the model
already solves. It changes the reward to pay less for those, and compares the
result with an unchanged round at two seeds.

Part of [vimBot](../../README.md). **The result is inconclusive on all three
readings:** the discounted round could not be told apart from the unchanged
one. It is kept here as one of the experiments that closed the question of more
RL on this model.

## The reward before the change

The trainer samples 8 answers per prompt and each is run in the sandbox.

| An answer that… | Reward |
|---|---|
| does not parse, raises a Vim error, or times out | 0 |
| runs but leaves the wrong text | 0.1 |
| leaves the right text | 1.0, plus a brevity bonus of up to 0.2 for a shorter command |

A correct answer earns that amount however many of the prompt's other samples
are also correct. In the logged rounds about half of the squared advantage,
which is what drives the update, sat on prompts the model already solved 5 to 7
times in 8. A round also sharpened wrong answers along with right ones.

## What changed

One thing. A correct answer's reward, brevity bonus included, is divided by the
square root of the number of correct answers among its prompt's 8 samples:

    reward(correct) = (1.0 + brevity bonus) / sqrt(k)        k = correct answers among the 8

Everything else in the table is untouched: the zero, the 0.1, and how the bonus
itself is computed.

| Correct among the 8 (k) | 1 | 2 | 4 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|
| A correct answer is paid | 100% | 71% | 50% | 41% | 38% | 35% |
| The prompt's weight in the update, before | 0.88 | 1.50 | 2.00 | 1.50 | 0.88 | 0 |
| The same, with the discount | 0.88 | 0.75 | 0.50 | 0.25 | 0.13 | 0 |

The two weight rows treat every correct answer as worth the same. The brevity
bonus varies that slightly and does not change the pattern.

- **It cannot teach a wrong answer.** Each prompt is a one-step problem, and a
  correct answer still earns more than any other: at least 0.35 against 0.1 for
  an answer that runs and leaves the wrong text. The code checks that on every
  call. The best policy under the discounted reward still answers correctly.
- **What it changes** is which prompts the update is spent on. A prompt solved
  once in 8 keeps its full weight, and one solved 7 times in 8 keeps a seventh.
- **What it does not add** is a new prompt.

## The comparison

Fixed in writing before the run:

- A discounted round against a control round from the same starting adapter,
  the same seed, the same prompts and the same trainer settings. Two seeds.
  Each round is 818 steps and takes 4.5 to 4.8 hours on an RTX 3090.
- Read on the 295 validation rows that chose nothing.
- Three readings, because the discount targets how the model spreads its
  samples: the reranker's pick among 8 samples (primary), whether any of the 8
  is right, and the single greedy answer.
- A reading counts as a gain only if the interval of the two seeds pooled
  clears zero.

## Result: inconclusive at both seeds and pooled

Discounted round minus control, in points, with 95% intervals:

| Reading | Seed 42 | Seed 7 | Two seeds pooled |
|---|---|---|---|
| The reranker's pick among 8 samples | +0.7 (−3.7 to +5.1) | +1.0 (−3.1 to +5.1) | +0.8 (−2.4 to +4.1) |
| A right answer among the 8 samples | +3.4 (−0.7 to +7.8) | +1.7 (−2.4 to +5.8) | +2.5 (−0.5 to +5.6) |
| The single answer | +0.0 (−4.1 to +4.4) | +4.4 (+1.0 to +8.1) | +2.2 (−0.5 to +5.1) |

- Every pooled interval includes zero, so no reading shows a gain.
- All of them lean positive, and one cell clears zero by itself: the single
  answer at seed 7. The same reading is +0.0 at seed 42, which is why one seed
  is not taken as a result here.
- A second reward shape, a penalty when every sample of a prompt is wrong, was
  also inconclusive ([`../grpo_penalty/`](../grpo_penalty)). On these prompts
  the shape of the reward is not the lever.

## A gate before the real rounds

A reward change that never reaches the loss would also read as no difference.
So before either real round, `run.sh` trains six discounted steps in a
throwaway folder, pausing after the first and resuming, and `gate.py` checks the
logs. It passes only if every logged reward is the discounted one for its prompt
group, and the advantages the trainer logged are the ones those rewards give. In
the run, all 192 logged advantages were reproduced.

## Pause and resume

The whole run is about 11 hours of GPU time on a card that has other uses, so
it is built to stop and continue.

```bash
bash scripts/grpo_discount/launch.sh     # start, or resume after a pause, a crash or a reboot
bash scripts/grpo_discount/pause.sh      # pause wherever it is; returns when the card is free
```

A paused round finishes its optimizer step, writes a checkpoint and exits, so
nothing is lost. `launch.sh` skips finished stages and does nothing if the run
is already going.

## Files

| File | What it does |
|---|---|
| `discount.py` | The reward transformation. Standard library only |
| `train_grpo_discount.py` | A copy of [`../train_grpo_gated.py`](../train_grpo_gated.py) with the discount added. `--match-discount 0` is the original trainer exactly |
| `gate.py` | The check that the discount reached the loss |
| `run.sh` | The driver: one lock, waits for an idle card, a watchdog, the pause file, every stage resumable |
| `launch.sh`, `pause.sh` | Start or resume, and pause |
| `report.py` | The three readings per seed and pooled, and descriptive tables |
| `test_grpo_discount.py` | The tests |

Running it needs a GPU, a dataset in the project's case format, the starting
adapters and the reranker from [`../reranker/`](../reranker). None of those are
published. The code calls the reranker the verifier.

## Tests

```bash
python3 scripts/run_tests.py scripts/grpo_discount
```

No GPU and no dataset. They check the discount by hand and against its closed
form, the trainer copy against the original line by line, the gate, the
driver's pause and resume paths on stand-in programs, and the report on made-up
files.
