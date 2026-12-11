# Fine-tuning a 27-billion-parameter model on a 24 GB card

**The run: 4 hours 26 minutes on one RTX 3090, at a peak of 17.92 GiB of
allocated GPU memory.** Qwen3.5-27B does not fit on that card for training in
the usual way. With its base quantized to 4 bits (QLoRA) and two small changes
to how memory is used, it does, and the result is the strongest single model in
the project.

Part of [vimBot](../../README.md). The trainer is the project's ordinary one,
[`../train_sft.py`](../train_sft.py), unchanged. This folder adds only what the
larger model needs.

## The result

| Evaluated how | Test tasks solved (of 429) |
|---|---|
| By the training library, right after training | 290 (67.6%) |
| Through vLLM, as it would be served ([`../serve27b/`](../serve27b)) | 291 (67.8%) |
| For comparison: the served 4B | 233 (54.3%) |

The two 27B figures are the same weights run by two different engines, and they
differ by one task. The main README quotes the served one.

## How it fits

The card has 24 GiB. Under WSL2 about 22 are usable, and going past that does
not fail: the card pages to system memory and each step takes about ten times
as long. So the budget is a hard one.

| What takes memory | How much |
|---|---|
| The base model, stored in 4 bits | about 16.5 GiB |
| The adapters being trained, and the optimizer's bookkeeping for them (116.7 million parameters) | about 1.7 GiB |
| Intermediate values kept for the backward pass, with gradient checkpointing | about 1 GiB |

That already leaves little room, and two things pushed it over until they were
changed (`train_27b.py`):

1. **The word-lookup table was moved off the GPU.** The model's first step is
   to look each input token up in a large table (2.37 GiB). Nothing is computed
   in that table, so it can sit in ordinary system memory and hand over just
   the rows each batch needs. The lookup is exact, so the result does not
   change.
2. **The loss stopped making a temporary copy of the output layer.** To score
   its answers the trainer multiplies by the model's large output layer. It did
   that in small pieces, which is cheap, but for each piece it first made a
   higher-precision copy of the whole layer: about 7 GiB that existed only for
   a moment. The first trial run died there. The copy was converted straight
   back to the model's working precision anyway, so skipping it gives
   bit-identical values on the GPU.

A third change only logs pace and memory, and projects the run's length again
every 50 steps.

**Measured:** 17.92 GiB peak allocated and 18.49 GiB reserved, 21 seconds per
optimizer step over 615 steps, and 4 hours 26 minutes of wall clock including
the evaluations during and after training.

## A probe before the long run

`run.sh` does not start the full run until a short one has passed. The probe
trains for 8 optimizer steps on the 256 longest training rows, which is the
worst case for memory, then runs one evaluation and the reload that the final
evaluation uses. It passes only if training finished, reserved memory stayed
under 20.5 GiB, and the evaluation answered in the right format. A failure at a
micro-batch of 4 is retried once at 2.

## Recipe

Rank-16 adapters (alpha 32) on all linear layers, learning rate 1e-4 with a
cosine schedule, 3 epochs, an effective batch of 32 (4 by 8), sequences up to
1,024 tokens, a 4-bit NF4 base with double quantization, seed 42.

## Comparisons

The comparisons and what each would mean were fixed in writing before the run.
Intervals are 95%, from a paired bootstrap over the same rows.

| Compared with | Validation rows that chose nothing (295) | Test (429) |
|---|---|---|
| This model | 60.7% (61.8% on all 545 validation rows) | 67.6% |
| The fine-tuned 9B | +8.8 (+3.7 to +13.9) | +11.2 (+6.1 to +16.3) |
| The 4B, same recipe and same data | +10.2 (+5.1 to +15.6) | |
| The served 4B | | +13.3 (+8.4 to +18.2) |
| The 27B as released, with 8 retrieved examples | +6.1 (+0.7 to +11.9) | |
| The best system of the smaller models (4 samples each and a reranker) | | +1.7 (−2.5 to +6.1), inconclusive |

- Size is the largest single lever measured in this project. The same recipe on
  the same data gains 10 points going from the 4B to the 27B.
- Training still matters at this size: it adds 6 points over the same model
  given 8 retrieved examples.
- The answers stay short: 16.7 tokens on average, with no reasoning tokens, and
  94.2% of them run.
- **This is one run at one seed.** On the 4B a change of seed alone moves a
  result by about 5 points. The margins here are larger than that, but they have
  not been repeated.

## What the driver expects, none of it published

`run.sh` and the two report scripts read files that are not in the repository.

| Input | What it is |
|---|---|
| `runs/distill_2026-10-31/train_distilled.jsonl` | The training file: the project's 6,548 training cases, with some reference commands replaced by equivalent ones that smaller trained models prefer. [`../distill_targets/`](../distill_targets) builds it and verifies each replacement by execution |
| `runs/distill_2026-10-31/selfcheck.ok` | The marker that the file passed its self-check. The driver refuses to start without it |
| `data/splits/val.jsonl` | The dataset's validation split, for the evaluations during and after training |
| The evaluation logs of five other runs under `runs/` | What `report.py` compares against: the fine-tuned 9B, the 4B on the same data, the served 4B, and the 27B as released with and without retrieved examples |

It writes the adapter and its logs to `runs/qwen3.5-27b-sft-distill/`.

## Files

| File | What it does |
|---|---|
| `train_27b.py` | The ordinary trainer plus the changes above |
| `probe.py` | Builds the probe's inputs, then judges the probe run |
| `run.sh` | The driver: prepare, probe, train, report. It waits for an idle card and retries once |
| `report.py` | The validation comparisons |
| `test_report.py` | The test-set comparisons. Despite its name it is a report, not a test file |
| `explore.py` | Exploratory extras, not among the comparisons fixed beforehand: this model beside the pooled pick, and how much of validation the models cover together |
| `test_qlora27b.py` | The tests |

## Run it

This needs a GPU with 24 GB, the packages in
[`requirements-train.txt`](../../requirements-train.txt), and the inputs listed
above.

```bash
bash scripts/qlora27b/run.sh
```

## Tests

```bash
python3 scripts/run_tests.py scripts/qlora27b
```

No GPU. The memory changes are tested on a tiny model built from a
configuration: moving the table gives identical logits and generations and
frees the old copy, the adapter trains through it, and the changed loss agrees
with a full-precision one to rounding. Tests that need the training packages
skip without them.
