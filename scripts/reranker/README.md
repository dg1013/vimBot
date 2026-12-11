# A reranker that picks among sampled answers

The served model often produces the right command without choosing it. Sampled
eight times, it has a correct command among the eight on 67.8% of test tasks,
yet its single answer solves 54.3%, and a majority vote over the samples only
56.2%. This folder trains a second, small adapter that reads each candidate and
picks one.

Part of [vimBot](../../README.md).

## Two different checkers

This page talks about two things that judge a command. They are easy to mix up,
and only one of them is the subject here.

| | The reranker | The execution check |
|---|---|---|
| What it is | A learned model, trained in this folder | Code: [`../../src/executor.py`](../../src/executor.py) and [`../../src/evaluate.py`](../../src/evaluate.py) |
| What it reads | The instruction, the cursor, the text and one candidate command | The command and the text, plus the expected result |
| What it does | Predicts whether the command would make the requested edit. It runs nothing | Runs the command in sandboxed Vim and compares the text with the expected text |
| Can it be wrong? | Yes. It is a prediction from text | It is the definition of solved: the text matches or it does not |
| Where it is used | To **pick** an answer when the system is in use | To **label** the reranker's training examples, and to **score** every pick against the expected edit |

The reranker has to work from text because of a rule of the project: in real
use the sandbox may decide whether to ask a question, but it may not choose the
answer. And when the system is in use there is no expected result to compare
with. The code calls the reranker the verifier.

## The reranker

For each candidate it answers yes or no: would running this command make
exactly the requested edit? Its score is logit(yes) − logit(no), and the
candidate with the highest score wins. It never sees the expected text or the
reference command.

## Training it

- **Examples.** One per prompt and distinct sampled command, labeled by the
  execution check: 1 if the command produced the expected text, 0 if it ran and
  left the wrong text or Vim rejected it. Answers that do not parse are dropped.
  The result is 13,063 examples from 3,421 training prompts, 4,241 of them
  positive.
- **No leakage.** The examples come from the served model's own samples on
  training prompts, and the builder refuses any validation or test id.
- **The model.** Supervised fine-tuning on the one answer token, with a
  low-rank adapter (LoRA: rank 16, alpha 32, learning rate 1e-4, 2 epochs,
  effective batch 32). It starts from the task model with its adapter merged
  in, so it begins knowing the task.
- **Selection.** The checkpoint is chosen by how often it picks a right command
  on 250 validation rows, not by loss. The other 295 validation rows are
  reported and never selected on.
- **Two sizes.** A reranker built on the 4B and one on the 2B, which would be
  cheaper to serve.

## Results

On the 429-task test set, over the same eight samples per task. Every pick is
scored by the execution check.

| How the answer is chosen | Tasks solved |
|---|---|
| The model's single answer | 54.3% |
| Majority vote over the samples | 56.2% |
| The 2B reranker | 58.3% (25 gained, 8 lost, p = 0.005) |
| **The 4B reranker** | **59.9%** (37 gained, 13 lost, p = 0.001) |
| *Upper bound: a correct command is among the eight* | *67.8%* |

- **The last row is a ceiling, not a system.** It is what a reranker that never
  erred would score on these samples, and none can pass it without drawing
  different samples.
- The 4B reranker closes 5.6 of the 13.5 points between the single answer and
  that ceiling. On the 295 validation rows that chose nothing it gives 54.6%
  against 50.5% (p = 0.043).
- Most of the gain is on the hardest of the three difficulty tiers: 45.5% to
  53.4% on its 264 tasks. The middle tier does not move.
- As a classifier of single candidates it reaches an AUROC of 0.86.
- **It competes with the clarifying question for the same tasks.** Where the
  asking rule does not ask, six or more samples already agree and there is
  little to pick between. Using the reranker's own score to decide when to ask
  reads 61.3% against the rule's 59.7%, which is inconclusive (p = 0.39).

The test comparison, the reranker's checkpoint and its settings were fixed in
writing before the test set was scored. What came next: the same reranker over
samples pooled from two models, in [`../serve_pooled/`](../serve_pooled).

## Files

| File | What it does |
|---|---|
| `verifier_lib.py` | The reranker's prompt, the picking rules, the statistics and the scoring |
| `build_examples.py` | Turns stored samples and their execution verdicts into labeled examples |
| `train_verifier.py` | Trains a reranker and keeps the checkpoint that picks best |
| `score.py` | Scores a file of candidates with a trained reranker |
| `rerank_eval.py` | The report: every picking rule on the same samples, with paired tests |
| `run_reranker.sh` | The driver: examples, a smoke run, both rerankers, the validation report. It stops before the test set |
| `test_reranker.py` | The tests |

## Run it

This needs a GPU, a dataset in the project's case format, a trained adapter and
its stored samples (from [`../probe_difficulty.py`](../probe_difficulty.py)).
None of those are published. The paths are set at the top of the driver.

```bash
bash scripts/reranker/run_reranker.sh
```

## Tests

```bash
python3 scripts/run_tests.py scripts/reranker
```

No GPU, no model and no dataset.
