# vimBot

**vimBot translates plain-English editing requests into Vim commands and checks
each answer by running it.** On 429 human-reviewed tasks, supervised fine-tuning
and reinforcement learning raised a 4-billion-parameter model from 59 correct
edits to 233. A 27-billion-parameter model trained on the same 24 GB GPU solved
291.

It is for people who train or evaluate language models. The sandbox, the scorer,
the trainers and the serving code are all here, for a task where every answer can
be checked by running it.

By **Denson**.
He set the task and its limits, read and judged each of the 429 held-out test
tasks, and decided which experiments got GPU time.

## Three tasks, scored by running them

Vim is a text editor driven by short typed commands: `dd`, for example, deletes a
line. A task is a request, a text, and the text the edit must produce. Here are
three made-up ones, each with a reference command and a second command of the
kind a model writes:

| Request | Reference command | Prediction | Does it run? | Is the text right? |
|---|---|---|---|---|
| delete every blank line | `g/^$/d` | `v/./d` | yes | yes |
| delete the first line | `dd` | `1d` | yes | yes |
| replace cat with dog everywhere | `%s/cat/dog/g` | `s/cat/dog/` | yes | **no** |

The scorer runs each command in a sandboxed Vim and compares the text it leaves
with the expected text. The reference commands score **3 of 3** and the
predictions **2 of 3**. Both runs take seconds on a laptop, with no model and no
GPU: the commands and their output are under
[Try it without a GPU](#try-it-without-a-gpu).

- **A different command can make the right edit.** `v/./d` deletes the lines that
  hold no character and `g/^$/d` the lines that are empty, which are the same
  lines. `dd` is two keystrokes and `1d` an ex command, and both delete the first
  line, where the cursor is. The scorer never compares commands, so both
  predictions pass. Comparing them as strings would have failed two right
  answers.
- **A command that runs can still be wrong.** `s/cat/dog/` is a correct Vim
  command and raises no error. It replaces the first `cat` on one line, and the
  text holds three, so two are left. That answer is **valid** and **not solved**.
  The results below count the two separately, as "answers that run" and "tasks
  solved".

A task is **solved** when running the answer in Vim leaves exactly the expected
text. Nothing else counts. Each task gets one attempt and there is no partial
credit.

That one check carries the rest of this page:

- **It is the RL reward.** In training the model samples eight answers to a
  request and each one is run. An answer that does not run earns 0. One that runs
  and leaves the wrong text, like the third prediction, earns 0.1. One that leaves
  the right text earns 1.0, plus up to 0.2 for brevity. There is no reward model
  and there are no human labels. See [The RL reward](#the-rl-reward).
- **It is the measure.** On 429 held-out tasks it counts 59 solved by the 4B as
  released, 207 after supervised fine-tuning, 233 after two RL rounds, and 291 by
  the fine-tuned 27B. See [Results](#results).
- **It decides what to serve.** The 27B solves 58 more of those tasks than the
  4B. Served, it takes a median 0.63 s a request against 0.17 s, and about seven
  times the GPU cost per solved task. The choice between the two, and a pool of
  smaller models, rests on those figures. See [Two decisions](#two-decisions).

## At a glance

- **The models.** Qwen3.5-4B and Qwen3.5-27B, open models, fine-tuned with
  low-rank adapters (LoRA). The 27B fits the card because its base is quantized
  to 4 bits (QLoRA).
- **The method.** Supervised fine-tuning (SFT), then reinforcement learning (RL)
  with Group Relative Policy Optimization (GRPO). The reward comes from running
  each sampled command. There is no reward model and there are no human labels.
- **What the repository covers, end to end.** Dataset generation filtered by
  execution, QLoRA fine-tuning, RL from verifiable rewards, execution-based
  evaluation, sandboxing of untrusted model output, serving with vLLM and
  measuring its cost, a Model Context Protocol (MCP) tool server, and a Neovim
  plugin that uses it.
- **Scale.** A 7,522-case dataset built and checked by execution for this
  project, more than 40 experiments (30 of them with the comparison rule written
  down before the run), and more than 2,000 automated tests.
- **Hardware.** Everything was trained, evaluated and served on one RTX 3090 with
  24 GB of memory.
- **Results that did not work are kept.** Most of what was tried after the first
  two RL rounds made no measurable difference or lost, and it is reported that
  way.

> **Short on time?** [Results](#results) and [Two decisions](#two-decisions) are
> the story.
> **Want to run something?** Go to [Try it without a GPU](#try-it-without-a-gpu).
> **Working on the code?** Go to the [Repository map](#repository-map) and the
> [Reference](#reference).

## Results

One test set throughout: 429 tasks that no model trained on, each one read and
verified by a person. 264 of them (62%) are in the hardest of the three
difficulty tiers.

### Training

| Model | Tasks solved | Answers that run | Answer length |
|---|---|---|---|
| Qwen3.5-4B as released, no fine-tuning | 59 of 429 (13.8%) | 58.5% | 23 tokens |
| + supervised fine-tuning | 207 (48.3%) | 92.1% | 17 |
| + a GRPO round, then a difficulty-gated GRPO round: **the served 4B** | **233 (54.3%)** | 89.7% | 16 |
| **Qwen3.5-27B, fine-tuned** | **291 (67.8%)** | 93.9% | 17 |

- One greedy answer per task. **Answer length** is the mean number of tokens in
  the answer over the test set. No model writes reasoning tokens: any reasoning
  tag counts as a format failure.
- Supervised fine-tuning does most of the work: 148 more tasks. The two RL
  rounds add 26 (+6.1 points, 95% interval +1.6 to +10.5).
- The 27B row is the model as served through vLLM. The training library's own
  evaluation of the same weights read 290 (67.6%).
- The exact model revisions are pinned in
  [`configs/models.yaml`](configs/models.yaml).

### Serving

Three systems, timed on the same card on the same day with vLLM 0.27.1:

| System | Tasks solved | Median latency | Tokens generated per request | GPU cost per 1,000 solved |
|---|---|---|---|---|
| The served 4B, one answer | 54.3% | 0.17 s | 13 | $0.007 |
| The 4B and a fine-tuned 9B, four samples each, a reranker picks one | 65.9% | 1.00 s | 91 | $0.15 |
| **The fine-tuned 27B, one answer** | **67.8%** | 0.63 s | 14 | $0.05 |

- **Tokens per request** were counted on the timing requests, which are shorter
  than the average test task. That is why the 4B reads 13 here and 16 above.
- **Cost** is an estimate of GPU time per solved task at an assumed $0.30 per
  GPU-hour. That is a stated rate, not a price quote, and the figure depends on
  how requests are batched (see [Two decisions](#two-decisions)).
- The reranker is a second small model that reads the candidates and picks one.
  It runs nothing. The code calls it the verifier.
- **Not measured:** a hosted frontier model as a baseline.

### With one clarifying question

Allowed to ask one question when its own sampled answers disagree, the 4B solved
256 tasks (59.7%) against 233 (54.3%) for one direct answer (p = 0.001).

- It asked on about 40% of the test tasks.
- The replies came from a simulated user: a second model that knows the intended
  result and stands in for a person. No people answered.
- With a reply that carries no information ("Please just go with the instruction
  as written."), the same rule solved 245 (57.1%). So about half of the gain is
  a second attempt on the tasks where the model was unsure. The part that
  depends on what the reply says, 2.6 points, is not statistically significant
  on this test set (p = 0.10).
- The first response, a command or the question, took a median 0.54 s and about
  170 generated tokens.

The fine-tuned 27B under the same rule read 70.0% against 67.8%, at 4.21 s to
its first response. That gain is clear over 724 held-out rows (+3.1 points, 95%
interval +0.8 to +5.5) and inconclusive on the test set alone. The protocol,
the simulated user and the controls are in
[`scripts/clarify/`](scripts/clarify).

## Two decisions

"Inconclusive" below means the 95% interval of the paired difference includes
zero, so the comparison cannot tell the two apart. The project's own reports
label that outcome "tied".

### Serving: one larger model, or two small ones and a reranker?

Before the 27B was trained, the best system here sampled the 4B and a 9B four
times each and let a reranker choose among the candidates. The fine-tuned 27B
then matched it with a single answer. Timed side by side (the three rows above):

- **Accuracy.** 67.8% against 65.9%. The difference is statistically
  inconclusive: +2.6 points, 95% interval −0.7 to +5.7, over 724 held-out rows.
- **Cost.** The pooled system costs about 3 times as much GPU time per solved
  task under the benchmark's batching rule. That rule lets a single-answer
  system batch concurrent requests, and counts the pool one request at a time,
  because one of its requests already fills the card. With both handling one
  request at a time, the pool costs about 1.6 times as much.
- **Parts.** One model and one endpoint, against two models, a reranker and two
  endpoints that have to fit on the card together.

By the rule written down before the run, that makes the 27B's single answer the
better system to deploy on one card. Putting the 27B into the pool was tried as
well, and added nothing measurable to the 27B alone. The whole comparison is in
[`scripts/serve27b/`](scripts/serve27b).

The 4B keeps a place. It answers in 0.17 s at about a seventh of the 27B's cost
per solved task, and it is the model the tool server in this repository serves.

### Research: a gain that did not survive a second seed

Fine-tuning the 4B on training answers distilled from five trained models gained
6.8 points on held-out validation rows (p = 0.008). Repeated with a second
random seed, the same change lost 2.7. Pooled, the two runs are inconclusive
(+2.0, 95% interval −1.7 to +5.8), and a change of seed alone turned out to move
a 4B run by about five points.

That result changed how later experiments were run:

- A training comparison on the 4B is run at two seeds and pooled.
- It is read on validation rows that no checkpoint selection used, and on the
  test set, with a paired test on the same rows.
- What each outcome will mean is written down before the run.
- A method is said to help only when its interval clears zero.

By that standard most later ideas were inconclusive, including three ways of
distilling the 27B into the 4B and two other RL reward shapes, and they are
reported that way. The 27B fine-tune is a single run. Its margins, 9 to 13
points, are larger than that seed noise, and it is labeled as one run.

## How it works

```mermaid
flowchart LR
    A["Instruction and<br/>the text being edited"] --> B["Fine-tuned model"]
    B --> C["One Vim command"]
    C --> D["Run it in a sandboxed Vim<br/>and compare the text"]
    D --> E["Dataset: keep only<br/>the cases that work"]
    D --> F["Evaluation: solved<br/>or not solved"]
    D --> G["Training: the<br/>reward for RL"]
```

A Vim command can be **checked by running it**. The project uses that one
property three times:

1. **To build the dataset.** A case is kept only if its reference command, run in
   the sandbox, turns the "before" text into the "after" text.
2. **To evaluate.** An answer is solved when it produces the expected text,
   whatever the command looks like. Comparing commands as strings would fail
   answers that are right.
3. **To train.** In the RL stage the model samples eight answers per instruction,
   each one is run, and the answers that produce the right text are rewarded.

In RL terms this is a small, complete **verifiable environment**: a task
distribution with graded difficulty, a sandboxed execution verifier, and a reward
function with terms that resist gaming.

| Stage | What happens | Where |
|---|---|---|
| Execution check | Runs one command in headless Vim inside a locked-down sandbox and returns the resulting text | [`src/`](src) |
| Dataset | 7,522 cases, all but six of them in 17 command categories, over 3 difficulty tiers, each validated by execution | builders in [`scripts/`](scripts) |
| Supervised fine-tuning | LoRA adapters trained on instruction and command pairs | [`scripts/train_sft.py`](scripts/train_sft.py) |
| Reinforcement learning | GRPO with the execution check as the reward | [`scripts/train_grpo.py`](scripts/train_grpo.py), [`scripts/train_grpo_gated.py`](scripts/train_grpo_gated.py) |
| Serving | A vLLM endpoint, and a tool server that asks one clarifying question when the model is unsure | [`scripts/serve/`](scripts/serve) |
| Editor plugin | In Neovim, puts the answer on the command line for the user to run or drop | [`scripts/nvim/`](scripts/nvim) |

## Try it without a GPU

**What you can reproduce.** The code that checks an answer is all here and runs
on a laptop. The examples below use it on three made-up tasks. The numbers in
[Results](#results) cannot be reproduced from this repository alone: they need
the dataset and the trained adapters, which are not published.

Clone the repository and open a terminal in its folder. You need x86-64 Linux,
Python 3.11 or later, full Vim (the `vim.basic` build, not vim-tiny),
`bubblewrap`, and `unshare`, `nsenter` and `prlimit` from util-linux. The code in
`src/` has no Python dependencies. On Debian or Ubuntu:

```bash
sudo apt install vim bubblewrap
```

Two things can stop a first try:

- **An older Python.** Ubuntu 22.04's own `python3` is 3.10, and the first command
  then ends in `No module named 'tomllib'`.
- **A system that forbids user namespaces,** which the sandbox needs.
  `unshare --user --map-root-user true` prints nothing when they are allowed.

**Run one command.** The result goes to standard output and nothing is written
to disk.

```bash
python3 src/executor.py --text 'state("open")' --mode keys --command 'ci"done<Esc>'
```

```
[was_valid=True rc=0]
state("done")
```

**Score answers by execution.** Three made-up cases and three predictions. Two
of the predictions use a different command from the reference.

```bash
cat > cases.jsonl <<'EOF'
{"id": "demo-1", "category": "global", "instruction": "delete every blank line", "mode": "ex", "buffer_before": "milk\n\neggs\n\nbread\n", "gold_command": "g/^$/d", "buffer_after": "milk\neggs\nbread\n"}
{"id": "demo-2", "category": "line-ops", "instruction": "delete the first line", "mode": "keys", "buffer_before": "draft\nmilk\neggs\n", "gold_command": "dd", "buffer_after": "milk\neggs\n"}
{"id": "demo-3", "category": "substitute", "instruction": "replace cat with dog everywhere", "mode": "ex", "buffer_before": "cat and cat\nhot cat\n", "gold_command": "%s/cat/dog/g", "buffer_after": "dog and dog\nhot dog\n"}
EOF
cat > preds.jsonl <<'EOF'
{"id": "demo-1", "command": "v/./d"}
{"id": "demo-2", "command": "1d", "mode": "ex"}
{"id": "demo-3", "command": "s/cat/dog/"}
EOF
python3 src/evaluate.py --cases cases.jsonl
python3 src/evaluate.py --cases cases.jsonl --predictions preds.jsonl --show-failures
```

The first call runs each case's own reference command and scores 3 of 3. That
self-check validates a dataset and the executor against each other. The second
call scores the three predictions. All three run, but only two make the
requested edit, so it prints this and **exits with status 1 on purpose**:

```
vimBot eval (predictions): 3 cases
  valid       3/3
  exec_match  2/3

  category           n  valid  match
  global             1      1      1
  line-ops           1      1      1
  substitute         1      1      0

failures:
  demo-3: 's/cat/dog/' [rc=0]
    got: ['dog and cat', 'hot cat']
```

These are the three tasks at the top of this page. Two predictions pass with a
command that is not the reference, and the third runs without an error and
leaves the wrong text, so it is valid and not solved. The evaluator exits 0 only
when every case is solved, which lets a script use it as a gate.

**Run the tests.** The suite runs with only `pytest` and `pyyaml` installed:

```bash
pip install -r requirements-dev.txt
python3 scripts/run_tests.py
```

That gives 1,810 passed and 223 skipped, in under two minutes on the
development machine. Most of the skipped tests need the packages in
`requirements-train.txt`, Neovim, or the dataset and run outputs, which are not
published. The other counts are under [Tests](#tests).

## What the experiments showed

Numbers are on the 429-task test set unless a line says validation.

1. **Supervised fine-tuning does most of the work.** It takes the 4B from 59
   solved tasks to 207, and the share of answers that run from 58.5% to 92.1%.
2. **RL with an executed reward adds 26 solved tasks, then stops paying.** Two
   rounds take 207 to 233 (+6.1 points, 95% interval +1.6 to +10.5). Every later
   RL experiment was inconclusive or worse on its main comparison: two other
   reward shapes, harder prompt mixes, larger sample groups, other starting
   points. One is written up in [`scripts/grpo_discount/`](scripts/grpo_discount).
3. **A bigger model beats cleverer methods on a small one.** The same recipe
   scores 27.0 / 34.1 / 44.4 / 48.3% on validation at 0.8B / 2B / 4B / 9B. QLoRA
   fits the 27B on the same 24 GB card (17.9 GiB peak, 4.4 hours), and that
   single run solves 67.8%, 13 points above the served 4B. See
   [`scripts/qlora27b/`](scripts/qlora27b).
4. **More data still pays:** +8.2 validation points per doubling, measured at
   25%, 50% and 100% of the training data (95% interval +5.4 to +10.8). A
   targeted batch of 926 prompts for one category gained only +1.0 there: the
   new prompts did not resemble the held-out ones.
5. **Asking when unsure helps, and about half of the gain is the second
   attempt.** The sandbox runs eight sampled answers; if the most common
   *result* is shared by five or fewer, the model asks one clarifying question.
   With simulated replies that takes 54.3% to 59.7%, asking on 40% of tasks; a
   reply that says nothing gives 57.1%. The threshold was set on validation
   before any test sample was drawn. The served rule is in
   [`scripts/serve/`](scripts/serve).
6. **A learned reranker beats a majority vote and is now the bottleneck.**
   Trained on samples the executor labeled, it picks one of eight and takes the
   4B from 54.3% to 59.9% (p = 0.001); the vote gives 56.2%. With 128 samples
   each from the 4B and the 9B, a correct command is among the candidates for
   89.0% of tasks, yet the pick is no better than at four each (65.9%). See
   [`scripts/reranker/`](scripts/reranker) and
   [`scripts/serve_pooled/`](scripts/serve_pooled).
7. **Retrieval is not a substitute for training.** The five most similar
   training examples in the prompt (BM25 keyword retrieval) lift the 4B as
   released from 13.8% to 34.0%, half the gap to the fine-tuned model; five
   random ones lower it to 10.0%. On the fine-tuned model retrieval changes
   nothing measurable (−1.9, inconclusive). The leakage check is in
   [`scripts/retrieval/`](scripts/retrieval).
8. **Distilling the 27B into the 4B was inconclusive three ways:** soft targets,
   on-policy distillation, and training on the 27B's written reasoning.
9. **One seed can fake a result.** A change gained 6.8 validation points at one
   seed and lost 2.7 at a second. See [Two decisions](#two-decisions).
10. **The sandbox had to move into the kernel.** An earlier design, a static
    command screen plus Vim's restricted mode, was bypassed sixteen ways in
    testing; each bypass became a regression test. Vim now runs in a box with a
    near-empty filesystem, no network and a 57-syscall allowlist. It adds about
    3 ms per call and ran 188,727 calls in a row with no failed start. The
    design and what was rejected are in
    [`scripts/sandbox_containment/`](scripts/sandbox_containment).

## What is built and what is not

As of December 2026:

- **Built and measured:** the sandboxed executor and the evaluator, the dataset
  pipeline and the corpus, zero-shot and fine-tuned rows for nine open models,
  the SFT and GRPO trainers (an RL run checkpoints and resumes after an
  interruption), vLLM serving with latency, throughput and cost, and an MCP
  server that offers the model to other tools.
- **Built and tested with scripted answers, not measured:** a first version of a
  Neovim plugin. Its tests drive a real Neovim against a scripted tool server,
  and one of them runs the real tool server and sandbox with a scripted model.
  They show what the plugin does with an answer, not how good the answers are:
  no figure on this page comes from the plugin.
- **Not yet run on the GPU:** the plugin against the served model, and texts
  longer than the 19 lines the model was trained on.
- **Not built:** a build that runs without a GPU.
- **Not measured:** a hosted frontier model as a baseline, and replies from real
  people to the clarifying question.
- **Not published:** the dataset, its splits and the run outputs, which include
  the trained adapters. They are private for now.

## Train and serve

This needs a GPU, the pinned packages in `requirements-train.txt`, and a
dataset of your own in the [case file format](#case-file-format), since the
project's dataset is not published. The trainers, the scorer and the tool server
take `--model <name>` from the registry.

```bash
python3 scripts/baseline.py   --model qwen3.5-4b --cases test.jsonl
python3 scripts/train_sft.py  --model qwen3.5-4b --train train.jsonl --val val.jsonl
python3 scripts/train_grpo.py --model qwen3.5-4b --train train.jsonl --val val.jsonl
python3 scripts/baseline.py   --model qwen3.5-4b --cases test.jsonl --adapter runs/qwen3.5-4b-grpo/best --condition grpo
```

1. The first line scores the model as released.
2. The second fine-tunes it and writes `runs/qwen3.5-4b-sft/`.
3. The third continues that adapter with **one** GRPO round and writes
   `runs/qwen3.5-4b-grpo/`. The served 4B had a second, difficulty-gated round
   ([`scripts/train_grpo_gated.py`](scripts/train_grpo_gated.py)), which this
   short example leaves out.
4. The fourth scores the adapter. `--condition grpo` labels the row and files it
   with the GRPO run. Without it the scorer labels any adapter `sft` and writes
   into the SFT run's folder.

To serve the result, merge the adapter and start the endpoint:

```bash
python3 scripts/serve/merge_adapter.py --adapter runs/qwen3.5-4b-grpo/best --out runs/serve/qwen3.5-4b-served --probe-case val.jsonl
bash scripts/serve/serve.sh
```

`serve.sh` starts vLLM's OpenAI-compatible endpoint on port 8011 and stays in
the foreground, so it occupies its terminal. It calls `conda run -n vimBot`, so
it expects a conda environment of that name. The endpoint is ready when this
lists the model:

```bash
curl -s http://127.0.0.1:8011/v1/models
```

The tool server speaks MCP over standard input and output, so an MCP client
such as Claude Code or Claude Desktop starts it itself from an entry like this
one. `python3` is the interpreter that has the training packages, and the path
is where the repository was cloned:

```json
{"mcpServers": {"vimbot": {"command": "python3",
  "args": ["/path/to/vimBot/scripts/serve/mcp_server.py", "--endpoint", "http://127.0.0.1:8011"]}}}
```

It offers two tools. `vimBot_translate(instruction, buffer, cursor_line, cursor_col)`
returns a command, or a clarifying question when the model's sampled answers
disagree. `vimBot_reply(dialogue_id, reply)` returns the command after the
user's answer. Sampled commands are run only on a copy of the text, and neither
tool ever applies a command to the user's file: the user gets the command and
decides whether to run it.

**From Neovim.** The plugin in [`scripts/nvim/`](scripts/nvim) calls the same two
tools. `:VimBot delete every blank line` puts the answer on the command line,
typed but not run: Enter runs it and Esc drops it. It needs Neovim 0.10 or
later, the endpoint above and an interpreter that has the training packages. It
sends texts of up to 19 lines, the longest the model was trained on. In the
Neovim configuration:

```lua
vim.opt.rtp:prepend("/path/to/vimBot/scripts/nvim")
require("vimbot").setup({ python = "/path/to/python3" })
```

`:checkhealth vimbot` says what is missing. To try it without touching a file,
`python3 scripts/nvim/try_in_box.py notes.txt` opens a copy of `notes.txt` in a
Neovim that has the plugin loaded and runs in a bubblewrap box of its own.

## Repository map

Three files to open first: [`src/evaluate.py`](src/evaluate.py) decides whether an
answer is right, [`src/sandbox.py`](src/sandbox.py) is the box each command runs
in, and [`scripts/train_grpo.py`](scripts/train_grpo.py) turns that check into a
reward.

```
src/                 the execution check; standard library only
  executor.py        run one command in sandboxed headless Vim, return the resulting text
  sandbox.py         the box Vim runs in; it assumes Vim is already compromised
  scope.py           static screen that refuses damage-capable commands before Vim starts
  evaluate.py        execution-match scoring with a per-category breakdown
  prompt.py          the prompt text and the answer grammar, implemented once
  paste.py           renders a keystroke answer as one line that can be pasted into Vim
  settings.py        settings loader with a strict schema
configs/
  models.yaml        the model registry: one entry per model
  settings.toml      settings file; every key is commented out at its default
scripts/
  baseline.py        score a model, with or without an adapter
  train_sft.py       supervised fine-tuning
  train_grpo.py      RL with the execution check as the reward
  train_grpo_gated.py  the same, spending samples on prompts the model sometimes solves
  run_tests.py       run every test suite
  build_*.py, ...    dataset building, curation and splitting
  deep_regex/        converts regex-description corpora into validated Vim tasks
  serve/             vLLM launcher, the clarifying-question round trip, the MCP server
  nvim/              the Neovim plugin, a client of that server, and the box its tests run in
  <experiment>/      one folder per experiment, with its code and its tests
tests/               the core test suite
exports/             builds one spreadsheet of every dataset and run (needs the local data)
```

`scripts/` has 51 folders. An experiment folder holds its scripts, its tests
(`test_*.py`) and, where a run is long, a launcher. `deep_regex/` and
`sandbox_containment/` are tested from `tests/` instead, and `never_review/`
holds one helper module.

[`scripts/`](scripts) opens on a page that finds the code behind a question,
and nine of the folders have a page of their own. Their names are links in
the index below.

<details>
<summary><b>The experiment folders under <code>scripts/</code>, by question</b></summary>

**Reinforcement learning**

| Folder | Question | Outcome |
|---|---|---|
| `fuel_probe/` | Is there anything left for RL to learn? Only prompts whose samples are partly right give a gradient. | A cheap probe to run before hours of training |
| `cliff_sft/` | Can supervised training teach the prompts RL never solves? | Learned 62% of them and lost 11 points on 250 validation rows; rejected |
| `cliff_recheck/`, `nearcliff_grpo/` | Do larger sample groups help on prompts solved only rarely? | The trained prompts improved and held-out accuracy fell; not kept |
| `grpo_opd/` | RL on top of a distilled starting point | Inconclusive |
| [`grpo_discount/`](scripts/grpo_discount), `grpo_penalty/` | Two other reward shapes: less credit for easy matches, a penalty when every sample is wrong | All six readings inconclusive |
| `grpo_sft_gated/`, `grpo_sft_gated_2ep/` | One and two difficulty-gated rounds straight from the SFT adapter | One round loses to the served model (−4.7); two rounds are inconclusive against it |

**Sampling, picking and ceilings**

| Folder | Question | Outcome |
|---|---|---|
| `ceiling/` | Can the model solve a task at all, given many samples? | At 128 samples a correct command exists for 78.1% of test tasks (4B) and 83.7% (9B) |
| [`reranker/`](scripts/reranker) | Can a learned reranker pick the right sample? | 54.3% to 59.9% |
| `methods_9b/` | Do the best methods carry over to the 9B? | The reranker does (+5.4); asking does not |
| [`serve_pooled/`](scripts/serve_pooled) | The pooled pick served on one card, priced at each sample count | 4 samples per model equals 8, at 29% less GPU time |
| [`retrieval/`](scripts/retrieval), `pick_examples/` | Retrieved examples in the prompt, against fine-tuning | Half of the fine-tuning gain with no training; nothing on top of it |
| `data_scaling/`, `global_additions/` | Is more data worth authoring? | +8.2 points per doubling; one targeted batch gained +1.0 |
| `comparison/`, `compare27b/`, `error_analysis/`, `remeasure/` | Reports that rebuild per-task outcomes from recorded runs | No training; they read what earlier runs saved |

**Asking a clarifying question**

| Folder | Question | Outcome |
|---|---|---|
| [`clarify/`](scripts/clarify) | Does a clarifying question help at all? Holds the protocol and the simulated user. | The base for every asking experiment |
| `ask_sft/`, `ask_grpo/` | Can the decision to ask be trained? | Both trained versions lost validation accuracy; rejected |
| `readings/` | List the instruction's possible readings before asking; then, ask when the sampled answers disagree | The 4B cannot list readings, so that did not help; the sample rule is the one served: +5.4 points with simulated replies |
| `ask_pick/` | Sample again after the reply; a probe on the hidden state as the trigger | Neither changed the best policy |
| `knowno/`, `knowno27b/` | Conformal prediction in the style of KnowNo: offer a calibrated menu of commands instead of a question | With a user who always chooses correctly it matches the rule; with a simulated user it loses |
| `ask27b/` | The same rule on the 27B | +3.1 points, at about 6 times the cost |

**The 27B: a larger model on the same card**

| Folder | Question | Outcome |
|---|---|---|
| `teacher27b/` | How good is the 27B with prompting alone? | On validation, 29.5% as released and 54.5% with 8 retrieved examples |
| [`qlora27b/`](scripts/qlora27b) | Can a 27B be fine-tuned on 24 GB? | Yes: 17.9 GiB peak, 4.4 hours, 61.8% on validation |
| [`serve27b/`](scripts/serve27b) | Served cost, and the 27B in a pool with the smaller models | 67.8% on test as served; its one answer matches the pool at lower cost, and the pool adds nothing to it |
| `retr27b/`, `sys4b/`, `vtime4b/` | Retrieved examples and the asking rule on the 27B, then the same systems on the 4B | The fine-tuned 27B with 8 examples and the rule reads 74.1%, the highest figure measured, at 10 s to a first response; every 4B system sits about 10 to 25 points under the 27B's |
| `distill_targets/`, `distill_followup/` | Fine-tune on answers distilled from five trained models | +6.8 at one seed, not replicated at a second |
| `teacher_probs/`, `kd27b/`, `opd27b/` | Distill the 27B into the 4B: soft targets and on-policy | Both inconclusive |
| `think27b/`, `think_long/`, `think_loop/`, `think_label/`, `think_train/`, `engine27b/` | The 27B with reasoning switched on, as a teacher only | It labels 250 of the 795 hardest training rows against 98 without reasoning; training the 4B on those labels or on the reasoning was inconclusive |

**Infrastructure**

| Folder | What it holds |
|---|---|
| [`serve/`](scripts/serve) | The vLLM launcher, the adapter merge, the round trip, the MCP server, and the latency and parity measurements |
| `nvim/` | The Neovim plugin, the box its tests run Neovim in, and a launcher for trying the plugin on a copy of a file |
| [`sandbox_containment/`](scripts/sandbox_containment) | The attack program that tests the box from inside, and `replay.py`, which re-checks every verdict after a Vim, C library or kernel upgrade |

</details>

## Reference

### The task

Input: an instruction in natural language, the text being edited (Vim calls it
the buffer), and the cursor position. Output: one command, in one of two modes.

- **ex**: commands typed after a colon, such as `%s/old/new/g`, `g/^$/d`, `sort`
  and `1m$`.
- **keys**: normal-mode keystrokes in angle-bracket notation, such as `dap`,
  `ci"done<Esc>` and `<C-a>`.

Scope: one command, one buffer, no plugins. Visual mode (by character, by line
and by block), marks, macro recording and expression substitutes are in. Edits
across several files are out by construction, and so are `:w` and `:q`: saving
and quitting belong to the harness, so a command that does either is invalid by
definition. The scope screen refuses shell commands, reads of other files,
`set write`, `:normal`, `:execute`, `:call` and macro playback (`@`). Named
registers stay out as well, since a request never says which register to use.

### Prompt and answer format

The prompt text is identical for every model, and
[`src/prompt.py`](src/prompt.py) is its only copy.

```
system: You translate natural-language editing instructions into a single
        vim command. Output exactly one line in the form
        "ex: <command>" or "keys: <keystrokes>". No explanation.

user:   Instruction: <instruction>
        Cursor: line <L>, column <C>
        Buffer:
        <<<
        <buffer_before>
        >>>
```

The first line of the answer must match `^(ex|keys): ?(.+)$`. Anything else is a
format failure and scores as invalid. So does any reasoning tag (`<think>`),
for every model, which keeps token and cost figures comparable between models.

### Case file format

One JSON object per line (JSON Lines), for every dataset the code reads.

| Field | Type | Meaning |
|---|---|---|
| `id` | string | unique |
| `category` | string | the kind of command, for the per-category breakdown |
| `instruction` | string | the request the model sees |
| `mode` | `"ex"` or `"keys"` | the mode of the reference command |
| `buffer_before` | string | the text before the edit |
| `gold_command` | string | a reference command |
| `buffer_after` | string | the text the edit must produce |
| `cursor` | `[line, column]` | optional, `[1, 1]` when absent |

A predictions file holds one `{"id", "command"}` object per line, with an
optional `"mode"` when the answer's mode differs from the case's.

### The dataset

7,522 cases: 6,548 for training, 545 for validation and 429 for testing.

- **Balance.** 17 command categories by 3 difficulty tiers, with a quota for
  each of the 51 cells; 46 are full and the other five are one or two cases
  short. Six more cases fall outside the 17 categories. In all, 2,060 cases use a
  single primitive, 2,134 add a range, count or flag,
  and 3,328 compose commands or use a regular expression with captures. 55% are
  ex commands and 45% keystrokes.
- **Sources.** About three quarters (5,557) were written for this project,
  drafted by a frontier language model or by hand against the quota cells. The
  rest (1,965) were adapted from public sources: two research corpora that pair
  English descriptions with regular expressions, and the test suites of
  open-source Vim emulators.
- **Validation.** Every case's reference command reproduces its "after" text in
  the sandbox, 7,522 of 7,522, and no case leaves the text unchanged.
- **Leakage.** No buffer template, reference command or paraphrase cluster
  appears in two splits. A test asserts it.
- **Review.** All 429 test cases carry a person's verdict against their current
  wording, and the validation cases were reviewed too.

### The sandbox

Commands written by a model are untrusted input. In real use the model also
reads the user's file, so whatever that file says can steer the commands it
samples. The sandbox therefore assumes that Vim itself is compromised, and every
call runs in a box built with [bubblewrap](https://github.com/containers/bubblewrap)
([`src/sandbox.py`](src/sandbox.py)):

- an empty, read-only root that holds only `/usr`, the linker cache, two devices
  and a scratch directory, so home directories, drives and sockets do not exist
  for the process inside;
- no network, no privileges, and its own process list;
- a seccomp allowlist of 57 system calls, with everything else refused;
- limits on memory, file size, open files and processor time, and no crash dumps;
- a fixed environment and a pinned Vim build, so the result cannot depend on the
  machine, the clipboard or the caller;
- results read back as hostile data: no links followed, no blocking, a size cap;
- a box that fails to start raises an error and is never scored as an invalid
  command.

Inside the box there is defense in depth: Vim's restricted mode (`-Z`),
`'nowrite'` around the untrusted command, `-u NONE -i NONE -n`, the static scope
screen, and a hard wall-clock timeout.

A kernel bug reachable through the allowed system calls is out of scope. That
would need a virtual machine.

### The RL reward

| An answer that… | Reward |
|---|---|
| does not parse, raises a Vim error, or times out | 0 |
| runs but leaves the wrong text | 0.1 |
| leaves the right text | 1.0, plus up to 0.2 for brevity |

The brevity bonus is paid only on a match, so a short wrong answer earns
nothing for being short. Cases that leave the text unchanged are kept out of the
dataset, so doing nothing can never count as a match. Rewards are computed by a
pool of eight threads around the executor, at about 17 ms per call.

### How comparisons are made

- Checkpoints are chosen on 250 validation rows. Results are read on the 295
  validation rows that selection never used, and on the test set.
- Two systems are compared on the same rows, with an exact McNemar test and a
  paired bootstrap interval.
- A method "helps" only when its interval clears zero. Otherwise it is reported
  as inconclusive.
- Where a decision depends on it, a run is repeated at a second seed and the two
  are pooled.
- Thirty experiments fixed their comparison and its meaning in writing before
  they ran.

### Swapping the model

The model is chosen by configuration, never by editing code.
[`configs/models.yaml`](configs/models.yaml) holds one entry per model: its
Hugging Face repository and pinned revision, chat-template options, stop
sequence and adapter targets. The scorer, the trainers and the tool server take
`--model <name>` and read that file, and results are stored under the registry
name, so a new model produces a row that is directly comparable with the others.
Nine open models have been through the same recipe this way. Experiment scripts
that study one particular model name its registry entry themselves.

### Settings

Settings resolve in the order command-line flag, then
[`configs/settings.toml`](configs/settings.toml), then the built-in default.
Unknown keys and wrong types are errors at startup.
`python3 src/executor.py --show-settings` prints every value in effect and the
layer it came from.

### Tests

2,063 tests: 1,175 in `tests/` and 888 across the 48 `scripts/` folders that
have tests, each folder in its own pytest process.

- With the dataset, the training packages and Neovim present, 2,054 pass and
  9 skip by design.
- In a fresh clone there is no dataset, so 1,961 pass and 89 skip (its 14
  checks of reference cases become one skip). Ten of the tests that pass need a
  model's tokenizer in the local cache, and skip without it.
- In a fresh clone with only `requirements-dev.txt`, 1,810 pass and 223 skip,
  or 1,863 and 170 with Neovim installed. The 98 tests that need the training
  packages skip too. Two test files skip whole and count as one skip each, so
  the total is lower.

The suite includes an adversarial battery of hostile commands (file writes,
shell escapes, hangs) that encodes bugs found during development, a list of
system calls the sandbox must never allow, a pin of the prompt text, and the
check that no split shares a template or a command with another.

### Stack

Python 3.11+, PyTorch 2.13, Hugging Face Transformers 5.16, PEFT, TRL 1.12
(`SFTTrainer` and `GRPOTrainer`), bitsandbytes for 4-bit QLoRA, vLLM 0.27, the
MCP Python SDK, Lua for the Neovim plugin, bubblewrap and seccomp, pytest, and
Weights & Biases for run logging. Exact versions are in
[`requirements-train.txt`](requirements-train.txt).

## License

Apache-2.0 for the code; see [`LICENSE`](LICENSE). The dataset is private for now.
