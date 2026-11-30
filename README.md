# vimBot

Fine-tuning a small open LLM (large language model) to turn natural-language editing instructions
into vim commands — with an **execution-based evaluation harness** as the
foundation, and (phase 2) **reinforcement learning from verifiable rewards**,
where the reward is "the command actually produced the right buffer."

```
"delete every blank line"                      →  :g/^$/d
"change the text inside the quotes to error"   →  ci"error<Esc>
"replace cat with dog everywhere"              →  :%s/cat/dog/g
```

## Why this shape

Vim commands are a *verifiable* target: run the predicted command in a
sandboxed headless vim and diff the buffer. That one property gives us

- **honest evaluation** — semantic equivalence for free (`:1d` and `dd` both
  pass; exact-match metrics would wrongly fail one of them),
- **execution-validated synthetic data** — generated training pairs are kept
  only if they actually work,
- **a reward signal** — enabling GRPO-style RL (reinforcement learning) fine-tuning with no reward
  model and no human labels.

Taken together, this project is a small but complete **verifiable RL
environment** — a task distribution with a controlled difficulty spread,
a sandboxed execution verifier, and a reward function with anti-gaming
terms — the same artifact class frontier labs now build and buy at scale
for post-training.

## Where it stands (2026-10-30)

| | |
|---|---|
| corpus | **7,522** validated cases, 17 categories × 3 tiers; 46 of the 51 quota cells full, the other five 1–2 rows short after the 2026-09-16 and 2026-09-25 reviews (7,541 rows before them) |
| gold self-check | 7,522 / 7,522 — every case's own command reproduces its buffer (2026-09-25) |
| splits | train 6,548 · val 545 · test 429 (test v2), frozen by id, no template or command spanning two splits |
| human verification | **429 / 429** test rows carry a human verdict against their current text; the 54 rows no sampled answer solved in the pass@k run were re-read on 2026-09-25 (31 reworded, 16 dropped) |
| baseline → SFT → GRPO | qwen3.5-4b zero-shot exec-match 13.8% → 48.3% after SFT round 1 → **54.3%** after GRPO and one difficulty-gated GRPO epoch, at 16 output tokens per answer (429-row test v2; all three greedy on the same stack, the SFT row re-measured on it 2026-11-24; this is the served 4B adapter) |
| asking first | the served 4B asks one clarifying question when its top sampled answer holds at most 5 of 8 samples: **59.7%** on test v2, asking on 40% of rows (+35 / −12 rows against never asking, McNemar p = 0.001; 2026-10-10) |
| served, one RTX 3090 | vLLM: the 4B's greedy answer 54.3% at 0.16 s p50 and $0.005 per 1,000 solved; the pooled pick (4 + 4 samples from the 4B and the 9B, the 4B as verifier) **66.0%** at 0.84 s and $0.11 per 1,000 solved, at a stated $0.30 per GPU-hour (2026-10-19/21) |
| size ablation | identical recipe on 0.8B / 2B / 4B / 9B: full-val exec-match 27.0 / 34.1 / 44.4 / 48.3%; the 4B stays primary (2026-09-10) |
| tests | **1,945 green** (2026-11-30): 1,146 in `tests/`, 799 across the 47 `scripts/` folders, each in its own process (`scripts/run_tests.py`); 9 skip by design. A fresh clone has no dataset, so there 1,843 pass and 89 skip (its 14 gold-case checks become one skip) |

The dataset, its splits and the run outputs behind these numbers are not
published in this repository.

## Repo layout

```
src/executor.py     sandboxed headless-vim runner (stdlib only) — the oracle
src/sandbox.py      the box vim runs in, which assumes vim is compromised
src/scope.py        static screen that refuses damage-capable commands before vim starts
src/evaluate.py     execution-match eval with per-category breakdown
src/prompt.py       the model I/O contract (prompt text and output grammar), implemented once
src/paste.py        keys-mode output rendered as one pasteable ex line
configs/            the model registry (models.yaml) and the settings file (settings.toml)
tests/              the core suite: executor, sandbox, screen, eval, data pipeline, training scripts
scripts/            corpus build and curation, training, serving, one folder per experiment
```

## Quickstart

```bash
# needs vim.basic (not vim-tiny), bubblewrap and Python 3.11+; src/ is stdlib only
python3 src/evaluate.py --cases cases.jsonl                    # gold self-check
python3 src/evaluate.py --cases cases.jsonl \
                        --predictions preds.jsonl              # score a model

# try a single command against a real file (the file is never modified)
python3 src/executor.py --file notes.txt --command '%s/cat/dog/g'
python3 src/executor.py --file notes.txt --command 'dd' --mode keys --line 2 \
                        > edited.txt      # the executor itself never writes files

# defaults live in configs/settings.toml; CLI flags win over it
python3 src/executor.py --show-settings          # what is actually in effect
python3 src/executor.py --settings my.toml ...   # use a different file

# every test suite, each scripts/ folder in its own pytest process; exits 1 if any fails
python3 scripts/run_tests.py
```

The corpus is not published, so `cases.jsonl` is a file of your own: one
JSON object per line with `id`, `category`, `instruction`, `mode` (`ex` or
`keys`), `buffer_before`, `gold_command`, `buffer_after`, and an optional
`cursor` (`[line, col]`, default `[1, 1]`). A predictions file holds one
`{"id", "command"}` object per line.

The self-check runs every case's own gold command and must score 100% —
it validates the dataset and the executor against each other. Run it in CI (continuous integration).

## Task definition

Input: a natural-language instruction, plus buffer context (`buffer_before`,
cursor position). Output: one command, in one of two modes:

- **ex** — Ex commands (`%s/…/…/g`, `g/^$/d`, `sort`, `1m$`)
- **keys** — normal-mode keystrokes with angle-bracket notation
  (`dap`, `ci"error<Esc>`, `<C-a>`)

Scope: one command, one buffer, no plugins. The frozen v1 exclusion list
was replaced on 2026-08-18 by an explicit per-command inventory, each
behavior measured through the executor, which admitted visual mode
(charwise, linewise, blockwise), marks, macro recording and expression
substitutes. Out by construction: multi-file edits, and `:w`/`:q` (file
persistence is the harness's job, so save/quit commands are *invalid* by
definition here). Refused by the scope screen: shell, reading other files,
`set write`, `:normal`/`:execute`/`:call`, and macro playback (`@`). Named
registers stay out too, since a request never says which register to use.

## Sandbox / threat model

Model-generated commands are untrusted input, and in real use the model reads the
user's file, so whatever that file says can steer the commands it samples. The
sandbox therefore assumes vim itself is compromised, and every call runs in a box
built with [bubblewrap](https://github.com/containers/bubblewrap) (`src/sandbox.py`):

- an empty, read-only root holding only `/usr`, the linker cache, two devices and a scratch directory,
  so home directories, drives and sockets do not exist for the process inside
- no network, no privileges, and its own process list
- a syscall allowlist of 57 names, with everything else refused
- limits on memory, file size, open files and CPU time, and no crash dumps
- a fixed environment and a pinned vim build, so the verifier's answer cannot depend
  on the machine, the clipboard or the caller
- results read back as hostile data: no following links, no blocking, size-capped
- a box that fails to start raises an error rather than scoring as an invalid command

Inside the box, defense in depth: `-Z` restricted mode, `'nowrite'` around the
untrusted command, `-u NONE -i NONE -n`, a static scope screen, and a hard
wall-clock timeout.

A kernel bug reachable through the allowed syscalls is out of scope. That would need
a VM.

## Data plan (phase 1)

No large public NL (natural language)→vim dataset exists, which makes the dataset itself a
contribution. Pipeline:

1. **Taxonomy first.** ~15 command categories (substitute, global,
   ranges/moves, text objects, operators+motions, counts, case ops,
   indent, join, increment, …) × difficulty tiers. Generation is quota'd
   per cell so the set stays balanced.
2. **Synthetic generation.** A frontier LLM generates
   (instruction, buffer_before, command, buffer_after) tuples per cell,
   with paraphrase diversity in the instructions (terse, verbose,
   imperative, "how do I…").
3. **Execution validation.** Every tuple runs through `executor.py`; keep
   only tuples where the command reproduces `buffer_after`. Rejected
   tuples go to a quarantine file — they're free hard-negative material
   for preference pairs later.
4. **Held-out eval.** A human-verified test slice (a few hundred cases),
   plus difficulty split. VimGolf challenges and vi.stackexchange are
   *inspiration* for eval coverage — check licensing before ingesting
   anything verbatim.

Target: ~5–20k validated training pairs; a few hundred eval cases.
**Status:** 7,522 pairs and a 429-case human-verified test slice (test v2),
so the data phase has met its target; the training rows in the table above
are measured against it.

## Training plan (phase 2)

- **Baselines before training** (this ordering is the whole discipline):
  zero-/few-shot scores for a frontier API (application programming interface) model and for the base open
  model. The fine-tune has to beat the base model and approach the
  frontier model to justify existing. The frontier rows are deferred for
  now, since they need API access to measure latency and token counts; the
  numbers above cover open models only.
- **SFT (supervised fine-tuning):** QLoRA (quantized low-rank adaptation) on a small open model. Pick by hardware:
  - free/Colab T4 class → 1.5–3B (e.g. Qwen coder-class small models)
  - single 24GB (4090/A10) → 7–8B QLoRA comfortably
  - A100/H100 access → 7–8B full-parameter or larger LoRA (low-rank adaptation) sweeps
  Unsloth is the least-friction single-GPU path; HF (Hugging Face) TRL (Transformer Reinforcement Learning) if you want the
  canonical stack.
- **Model-agnostic by design:** the student model is selected from a
  config registry (`configs/models.yaml`) — prompts, eval harness,
  GRPO (Group Relative Policy Optimization) reward, and all serving clients are identical across models, so
  swapping in a different LLM is a one-entry config change that yields
  a directly comparable results-table row.
- **RL (the headline):** GRPO with reward 1.0 when the buffer matches,
  plus a small brevity bonus paid only on a match; 0.1 for a valid command
  that leaves the wrong buffer; 0 for a parse failure, vim error or
  timeout. TRL's GRPOTrainer + `executor.py` as the reward function. This
  is RLVR (reinforcement learning from verifiable rewards) — the same recipe behind 2025-era
  reasoning models — on a task where you own the verifier end to end.
- **Error analysis between rounds:** per-category breakdown → find the
  failure cluster → targeted data. (The same loop as production intent-
  recognition tuning.)

## Serving & demo (phase 3)

- Merge LoRA → serve with **vLLM**; report latency/throughput.
- Quantize to **GGUF (GPT-Generated Unified Format)** so the model runs on CPU (central processing unit) via llama.cpp — enabling
  the demo: a small **neovim plugin** that sends the instruction, buffer
  and cursor to the local model and *shows the command for the user to
  run*; it never applies the command itself. Repair is user-driven: if the
  command errors or is wrong, the user re-invokes with the vim error text,
  which is appended to the prompt for one retry.
- **MCP (Model Context Protocol) server** (`scripts/serve/mcp_server.py`):
  `vimBot_translate` returns the model's command, or a clarifying question
  when its sampled answers disagree; `vimBot_reply` returns the command
  after the user answers.

## Definition of done

README results table (models × {valid%, exec-match%, tokens, latency,
cost/solved task}), reproducible train/eval scripts, the dataset (or its
generator), an MCP server exposing the model, the plugin demo
GIF. Together they cover: synthetic data generation
(frontier-teacher distillation), QLoRA SFT, RLVR/GRPO, execution-based
evals, RL-environment design, vLLM serving, quantization, and MCP.

## License

Apache-2.0 (code); see `LICENSE`. The dataset is private for now.
