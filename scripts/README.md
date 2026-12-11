# scripts/

Everything outside the execution check lives here: the scorer, the trainers,
serving, the dataset builders, and one folder per experiment. The execution
check itself, which runs a command in sandboxed Vim and compares the text, is
in [`src/`](../src).

Part of [vimBot](../README.md). This page helps you find the code behind a
question. The main README lists every experiment folder with its outcome, under
its [repository map](../README.md#repository-map).

## Find the code by the question you have

| If you want to know… | Look at |
|---|---|
| How is an answer judged right or wrong? | [`../src/evaluate.py`](../src/evaluate.py) compares the text Vim produced with the expected text. [`../src/executor.py`](../src/executor.py) runs the command, inside [`../src/sandbox.py`](../src/sandbox.py) |
| How was a model's score produced? | `baseline.py`: one answer per task, scored by execution, for a model as released or with an adapter |
| How was the model trained? | `train_sft.py` (supervised fine-tuning), then `train_grpo.py` and `train_grpo_gated.py` (reinforcement learning with the execution check as the reward) |
| How does the RL trainer choose what to practice on? | `probe_difficulty.py`, `select_frontier.py` and `difficulty.py` |
| How is it served, and what does a request do? | [`serve/`](serve) |
| What does serving cost, and which system should run? | [`serve27b/`](serve27b) and [`serve_pooled/`](serve_pooled) |
| How is the model's output kept from harming the machine? | [`../src/sandbox.py`](../src/sandbox.py), and [`sandbox_containment/`](sandbox_containment) for how it is tested |
| How was the dataset built and split? | The scripts under [Build the dataset](#build-the-dataset) |
| How does a larger model fit on the same card? | [`qlora27b/`](qlora27b) |
| Where are the experiments that did not work? | Most of the folders. [`grpo_discount/`](grpo_discount) is one written up in full |
| How do I run the tests? | `run_tests.py` |

## Conventions

- **Models come from one registry.** [`configs/models.yaml`](../configs/models.yaml)
  holds each model's repository, pinned revision and options. The scorer, the
  trainers and the tool server take `--model <name>` and read it. An experiment
  script that studies one particular model names that registry entry itself, and
  the shell launchers take the name from a variable. No script loads a model
  from an id written in code.
- **Scoring is always execution.** A script that reports accuracy generates
  answers and runs them through [`src/evaluate.py`](../src/evaluate.py). A loss
  curve is never the result.
- **Outputs go to `runs/<name>/`,** which is not published. A scored run leaves
  its raw completions, its predictions, a per-task log of what Vim did, and a
  summary.
- **Long runs can stop and continue.** The reinforcement learning (RL) trainers
  checkpoint and resume, and the longer experiments have a shell driver that
  skips the stages already finished.
- **Run from the repository root,** as in `python3 scripts/baseline.py --help`.

## Evaluate and train

| Script | What it does |
|---|---|
| `baseline.py` | Scores a model on a case file, as released or with an adapter (`--adapter`). It holds the one generation path: the trainers import it for their validation scores, so a score during training and a row of the results table come from the same code. With an adapter, pass `--condition grpo` for an RL adapter: the default label is `sft` |
| `train_sft.py` | Supervised fine-tuning (SFT) with low-rank adapters (LoRA). The checkpoint is chosen by generating on validation rows and running the answers |
| `train_grpo.py` | RL with Group Relative Policy Optimization (GRPO), continuing from an SFT adapter. The reward is the execution check's verdict on each sampled command |
| `train_grpo_gated.py` | The same trainer with one addition: it spends its samples on the prompts the model solves only some of the time, which is where the gradient is |
| `probe_difficulty.py` | Samples each training prompt several times and records how many of the samples are right |
| `select_frontier.py` | Sorts prompts by that record into never, sometimes and always solved, and writes the training file for a gated round |
| `difficulty.py` | The bookkeeping those three share |
| `checkpoints.py` | Decides which checkpoint a run may resume from. The trainers and the shell drivers ask the same code |
| `summarize_runs.py` | Rebuilds the results table from the summaries the runs wrote |

## Build the dataset

In the order a case travels. The dataset is private for now, so most of these
have no input in a fresh clone. They show how the data was built, and they run
on a dataset of your own in the same
[case file format](../README.md#case-file-format).

| Script | What it does |
|---|---|
| `generate_data.py` | Validates candidate cases by execution. A candidate is kept only if its command reproduces its "after" text and changes the text. The rest are set aside with the reason |
| `ingest_handcrafted.py` | Takes hand-written drafts, runs each command to produce the "after" text, applies the same gates and appends the rows |
| `make_v3_emulator.py`, `make_v3_candidates.py` | Build cases from the test suites of open-source Vim emulators. Each one is replayed in real Vim and kept only when Vim agrees exactly |
| [`deep_regex/`](deep_regex) | Converts corpora that pair English descriptions with regular expressions into validated Vim tasks |
| `apply_instructions.py` | Writes instructions onto mined cases, which arrive without one |
| `retarget_commands.py` | Replaces a mined case's command with an idiomatic equivalent, verified to give the same text |
| `canonicalize_buffers.py` | Gives every stored text exactly one trailing newline and derives the result again |
| `build_corpus.py` | Assembles a dataset from its per-source files and enforces its invariants |
| `select_datasets.py` | Combines chosen datasets into one case file |
| `build_splits.py` | Deals training, validation and test sets so that no duplicate, near-duplicate, text template or command sits on two sides, and checks it |
| `refresh_splits.py` | Updates the split files by id after curation, without dealing them again |
| `fileset.py` | Publishes files that only make sense together, such as the three splits, in one step |
| `pattern_features.py` | Buckets cases by the structure of their pattern, so that rare kinds are spread evenly over the splits |

## Curate

| Script | What it does |
|---|---|
| `apply_curation.py` | Applies a set of edits and deletions to cases. Each change is run again in Vim before it is accepted |
| `restore_dropped.py` | Puts dropped cases back. A drop keeps the whole case and its reason, so it can be undone |
| `case_profile.py`, `case_clause.py` | Find instructions whose answer depends on letter case without saying so, and word the missing clause in varied ways |
| `cursor_cols.py` | One rule for where a cursor may sit. Columns count bytes, as Vim counts them |
| `probe_blindness.py` | Checks that each case's text can tell its reference command from a sloppier one |

## Report

| Script | What it does |
|---|---|
| `dataset_stats.py` | Yield, counts per category and difficulty tier against quota, the balance between the two command modes, and length distributions |
| `dataset_report.py` | What the corpus holds, by category and by theme |
| `make_frontier_batches.py`, `ingest_frontier_preds.py` | Render the test cases as batches for a hosted model, and parse its replies into a predictions file. That baseline has not been run |

## Tests

`run_tests.py` runs every suite, which is `tests/` and each folder here that has
test files, each in its own pytest process. Name suites to run only those:

```bash
python3 scripts/run_tests.py scripts/serve tests
```

The tests need no GPU and no dataset. Tests that need the training packages skip
when those are not installed. The main README's [Tests](../README.md#tests)
section has the counts.

## Experiment folders

An experiment folder holds its scripts, its tests (`test_*.py`) and, where a run
is long, a shell driver. Nine have a page of their own:

| Folder | What it covers |
|---|---|
| [`serve/`](serve) | The vLLM endpoint, the clarifying-question round trip, and the tool server |
| [`serve27b/`](serve27b) | Which system to serve on one card: the fine-tuned 27B against the pooled smaller models |
| [`serve_pooled/`](serve_pooled) | Two smaller models and a reranker on one card, and why four samples each |
| [`qlora27b/`](qlora27b) | Fine-tuning a 27-billion-parameter model on a 24 GB card |
| [`clarify/`](clarify) | Does asking a clarifying question help? The protocol, the simulated user and the controls |
| [`reranker/`](reranker) | A learned model that picks among sampled answers |
| [`retrieval/`](retrieval) | Retrieved examples in the prompt, against fine-tuning |
| [`grpo_discount/`](grpo_discount) | An RL reward that pays less for answers the model already gets right |
| [`sandbox_containment/`](sandbox_containment) | The attack program and the replay that test the sandbox |
