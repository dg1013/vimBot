#!/usr/bin/env python3
"""LoRA (low-rank adaptation) SFT (supervised fine-tuning) on the vimBot corpus, TRL (Transformer Reinforcement Learning) path.

# [ask] begin
A copy of `scripts/cliff_sft/train_sft_cliff.py` -- itself a marked copy of
`scripts/train_sft.py` -- for **stage 1 of training the ask decision**
(2026-10-07). It continues the
served adapter on verified ask dialogues, placebo turns and replay. Two
changes, each marked `[ask]`:

* `build_dataset` passes through rows that already carry `prompt` and
  `completion` messages: the rows of scripts/ask_sft/build_set.py, each the
  exact message list the student is given at inference by
  scripts/clarify/dialogue.py, with the one turn that carries the loss.
  Dataset rows are built as before;
* the run is named `<model>-ask-sft` and its full-val row is labelled
  `ask-sft`.

Everything else is the cliff copy (pinned by scripts/ask_sft/test_ask_sft.py),
the cliff copy's own docstring included:
# [ask] end

# [cliff] begin
A copy of
`scripts/train_sft.py` for **SFT round 2 on the cliff shelf**
(2026-09-15): the prompts a GRPO policy never solves in G
samples return no gradient to GRPO whatever the sampler does, so they are
taught the one way that still reaches them -- supervised, on their gold
commands -- and then handed back to the gated GRPO leg as frontier prompts.
Every addition to the original is marked `[cliff]`; without `--adapter`
the script IS the original (pinned by scripts/cliff_sft/test_cliff_sft.py).

What `--adapter` changes, and nothing else:

* the policy is an existing adapter continued in place
  (`PeftModel.from_pretrained(..., is_trainable=True)`), not a fresh LoRA;
  its own `adapter_config.json` is the LoRA recipe and the CLI LoRA flags
  are not applied; the saved fp32 tensors are copied back bit for bit after
  the trainer is built (the 2026-09-13 lesson: on a quantized base TRL
  casts trainable weights to bf16, and upcasting cannot undo that);
* `--base-dtype auto` reads the adapter's base marker, as baseline.py does,
  so the adapter trains on the base it was trained against;
* the run is named `<model>-sft-cliff`, its full-val row is labelled
  `sft-cliff`, and train_config.json records what it continued from;
* a STOP file in the run directory, or one SIGTERM/SIGINT, stops the run
  after the current step (best/ is whatever the harness had selected;
  no final evaluation; exit 3). The round is short (~50 steps), so a
  relaunch restarts it rather than resuming -- the driver sets the partial
  run aside first.

The train file comes from scripts/cliff_sft/build_cliff_set.py: the cliff
rows plus a replay slice of solved prompts, so the update stays anchored
(on-policy RL forgets little because it moves the policy little; off-policy
SFT on a narrow, hard subset is exactly where forgetting comes from).

Usage:
    python scripts/cliff_sft/train_sft_cliff.py --model qwen3.5-4b \
        --adapter runs/qwen3.5-4b-grpo-gated/best \
        --train runs/cliff_2026-09-15/train_cliff_set_qwen3.5-4b.jsonl \
        --epochs 1 --lr 3e-5 --eval-every 20

The original's docstring follows unchanged.
# [cliff] end

Teaches the registry's student model to answer the fixed prompt with one line,
`ex: <command>` or `keys: <keystrokes>`, and judges it the only way this repo (repository)
accepts: generate on val, run the answer in the sandboxed vim, compare buffers.
Loss curves are diagnostics here, never the evaluation.

Six decisions are baked in. Each is a place where a plausible alternative
exists, so each is stated with the reason:

1. **The training example is the inference prompt plus the gold answer.**
   The rows are handed to TRL in prompt-completion form -- `prompt` is the
   message list from src/prompt.py, `completion` is one assistant turn holding
   the target line -- and TRL renders both through the model's own chat
   template. Rendering training data any other way trains on a distribution
   that is never served. Per-row `chat_template_kwargs` carry the registry's
   template flags (`enable_thinking: false` for Qwen3.5), which is TRL's
   mechanism for them; there is no such field on the config (configuration) object.

2. **Loss on the answer tokens only** (`completion_only_loss=True`). Prompt
   tokens are labelled -100 and contribute nothing. The fixed prompt carries the
   whole buffer, so it is roughly 110 of the ~120 tokens in a median example:
   training on it would spend most of the gradient teaching the model to
   predict buffers and instructions, text it never has to generate. TRL builds
   this mask exactly -- it tokenizes prompt and completion separately and
   concatenates, rather than tokenizing the whole string and guessing where the
   answer starts -- so the mask cannot drift off by a token at the boundary.

3. **LoRA r=16 alpha=32 on all linear layers**, base weights frozen. On
   this model that is 248 modules and 32.5 M trainable parameters, 0.77% of
   4.21 B, which is what keeps the optimizer state small enough to train a 4B
   model on one 24 GB (gigabytes) card. `all-linear` reaches both attention families here
   (8 full-attention layers, 24 gated-delta layers) and every MLP. The registry
   owns the target list, so a model swap needs no code change.

4. **Gradient checkpointing on.** Activations are recomputed in the backward
   pass instead of being stored: measured 16.3 GB peak with it on, and without
   it the same shape ran the card to its 24 GB ceiling. The cost is roughly a
   third more compute. This model's recurrent layers run in pure PyTorch
   where the fused kernels are not installed; correctness is unaffected,
   throughput is not.

5. **Effective batch 32 by accumulation** (8 x 4), not by a bigger micro-batch,
   which would not fit. The update is statistically the update of a batch of
   32. Packing stays off: it would raise throughput by filling the 1024-token
   window with several ~120-token examples, but correct packing needs
   attention that does not cross example boundaries, which here means kernels
   that are not installed.

6. **Checkpoint selection by val exec-match, not by val loss.** They disagree
   in the direction that matters: one wrong character is a small loss change
   and a failed command. The callback generates through
   `baseline.generate_predictions` -- the same function that produces the
   results table -- so a training-time number and a table number are
   comparable. Mid-training evals run on a seeded, category-proportional subset
   because a full val pass is ~7 minutes at batch size 1; the final number is
   over the full slice, with the best adapter reloaded exactly as
   `baseline.py --adapter` will load it.

Artifacts, all under runs/<model>-sft/:

    best/                    the adapter with the highest val exec-match
    final/                   the adapter as training left it
    eval_history.jsonl       one row per evaluation: step, exec-match, valid,
                             tokens, seconds
    train_config.json        every hyperparameter, library and hardware version
    completions_val.jsonl    the final full-val generations
    preds_val.jsonl          the prediction file for them
    exec_val.jsonl           what vim did with each of them (see src/evaluate.py)
    sft_val.json             the metrics summary, same shape as baseline_<split>.json

Then the results-table row comes from the same script as every other row:

    python scripts/baseline.py --model qwen3.5-4b --adapter runs/qwen3.5-4b-sft/best

Usage:
    python scripts/train_sft.py --model qwen3.5-4b
    python scripts/train_sft.py --model qwen3.5-4b --inspect 2      # show the
                                # rendered example and exactly which tokens
                                # carry loss, then exit without training
    python scripts/train_sft.py --model qwen3.5-4b --limit 64 --max-steps 2 \
                                --eval-subset 8                     # smoke
    python scripts/train_sft.py --model qwen3.5-9b --load-in-4bit   # QLoRA:
                                # the base held in NF4 because 18 GB of bf16
                                # weights do not fit beside training on 24 GB.
                                # Everything else in the recipe is unchanged,
                                # adapters included (fp32 in both paths), and
                                # the choice is recorded beside the adapter so
                                # baseline.py evaluates it on the same base.
"""
import argparse
import contextlib
import datetime
import json
import os
import pathlib
import platform
import random
import shutil
import signal   # [cliff]
import statistics
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")   # see baseline.py

REPO = pathlib.Path(__file__).resolve().parents[2]   # [cliff] one folder deeper than scripts/
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from evaluate import load_jsonl, load_jsonl_set, score, write_exec_log # noqa: E402
from prompt import messages_for_case, render_target          # noqa: E402
from baseline import (NF4, base_quant_name, file_digest, generate_predictions,   # noqa: E402
                      load_base, load_registry, publish, summarize, vim_version,
                      wandb_mode, write_base_marker)
from baseline import resolve_base_quant                       # noqa: E402  [cliff]

SUBSET_SEED = 20260908

# [cliff] begin
STOP_FILE = "STOP"          # same names and exit code as scripts/train_grpo.py
PAUSED_MARKER = "PAUSED"
PAUSED_RC = 3


def restore_adapter_weights(model, adapter_dir):
    """Copy the adapter's saved tensors into the (fp32) trainable parameters,
    bit for bit. Refuses silently-wrong loads: every saved key must land."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    tensors = load_file(str(pathlib.Path(adapter_dir) / "adapter_model.safetensors"))
    result = set_peft_model_state_dict(model, tensors)
    unexpected = list(getattr(result, "unexpected_keys", []) or [])
    if unexpected:
        raise RuntimeError("adapter tensors did not map onto the model: %s..." % unexpected[:3])
    return len(tensors)


def make_pause_callback(base, out_dir, on_pause=None):
    """train_grpo.py's pause, minus the checkpoint: a STOP file or one
    termination signal becomes "stop after this step". No checkpoint is
    written because the round is not resumed, only restarted; best/ is
    whatever the harness had selected. A second signal aborts at once."""

    class PauseOnRequest(base):
        def __init__(self):
            self.out_dir = pathlib.Path(out_dir)
            self.requested = None
            self.paused_at = None
            self._previous = {}

        def install_signal_handlers(self):
            def handler(signum, frame):
                if self.requested is None:
                    self.requested = signal.Signals(signum).name
                    print("\n  [pause] %s received: finishing this step, then stopping "
                          "(send it again to abort)" % self.requested, flush=True)
                    return
                signal.signal(signum, self._previous.get(signum, signal.SIG_DFL))
                raise KeyboardInterrupt
            for sig in (signal.SIGTERM, signal.SIGINT):
                self._previous[sig] = signal.signal(sig, handler)

        def check(self):
            stop = self.out_dir / STOP_FILE
            if self.requested is None and stop.exists():
                self.requested = "STOP file"
                stop.unlink()
            return self.requested

        def on_step_end(self, args, state, control, **kwargs):
            if self.check() is not None and self.paused_at is None:
                self.paused_at = state.global_step
                control.should_training_stop = True
                if on_pause is not None:
                    on_pause()
                print("  [pause] stopping after step %d (%s)" % (
                    state.global_step, self.requested), flush=True)
            return control

    return PauseOnRequest()
# [cliff] end


# --------------------------------------------------------------------- data

def build_dataset(cases, reg):
    """Dataset rows -> TRL prompt-completion rows, rendered by the model's template.

    `prompt` is exactly what `baseline.generate_predictions` sends at inference
    (`messages_for_case`), and `completion` is the one line the output grammar demands. Keeping
    both sides in src/prompt.py is what makes the contract single-copy.
    """
    from datasets import Dataset
    kwargs = reg.get("chat_template_kwargs") or {}
    rows = []
    for case in cases:
        row = {"prompt": messages_for_case(case),
               "completion": [{"role": "assistant",
                               "content": render_target(case["mode"],
                                                        case["gold_command"])}]}
        if kwargs:
            # TRL reads template flags per row; there is no config field for
            # them. Omitted entirely when empty -- an all-empty struct column
            # has no Arrow type.
            row["chat_template_kwargs"] = kwargs
        rows.append(row)
    return Dataset.from_list(rows)


# [ask] begin
_build_plain_dataset = build_dataset


def build_dataset(cases, reg):
    """Rows with `prompt` and `completion` messages pass through as they are;
    a file of dataset rows is built by the original. A file must be one or the
    other: a dialogue row's prompt is not `messages_for_case`'s."""
    from datasets import Dataset
    built = [("prompt" in c) for c in cases]
    if not any(built):
        return _build_plain_dataset(cases, reg)
    if not all(built):
        sys.exit("train file mixes dialogue rows and dataset rows")
    kwargs = reg.get("chat_template_kwargs") or {}
    rows = []
    for c in cases:
        row = {"prompt": c["prompt"], "completion": c["completion"]}
        if kwargs:
            row["chat_template_kwargs"] = kwargs
        rows.append(row)
    return Dataset.from_list(rows)
# [ask] end


def stratified_subset(cases, n, seed=SUBSET_SEED):
    """A category-proportional sample, deterministic across runs.

    Proportional rather than balanced: the point of a mid-training number is to
    approximate the full-val number, so the subset must keep val's category mix
    rather than over-weighting the rare categories.
    """
    if not n or n >= len(cases):
        return list(cases)
    by_cat = {}
    for case in cases:
        by_cat.setdefault(case.get("category", "?"), []).append(case)
    quotas, remainders = {}, []
    for cat, rows in by_cat.items():
        exact = n * len(rows) / len(cases)
        quotas[cat] = int(exact)
        remainders.append((exact - int(exact), cat))
    for _, cat in sorted(remainders, reverse=True)[:n - sum(quotas.values())]:
        quotas[cat] += 1
    rng = random.Random(seed)
    picked = []
    for cat in sorted(by_cat):
        rows = sorted(by_cat[cat], key=lambda r: r["id"])    # order before the
        rng.shuffle(rows)                                    # shuffle, so the
        picked.extend(rows[:quotas[cat]])                    # seed decides all
    return sorted(picked, key=lambda r: r["id"])


# ---------------------------------------------------------------- callbacks

@contextlib.contextmanager
def inference_mode(model):
    """Training leaves a model in a state generation cannot use.

    Gradient checkpointing forces `use_cache=False`, so generating under it
    recomputes the whole prefix for every token. Both are restored on the way
    out, including after an exception, or training silently resumes without
    checkpointing and runs out of memory.
    """
    was_training = model.training
    checkpointing = bool(getattr(model, "is_gradient_checkpointing", False))
    cfg = model.config
    cached = getattr(cfg, "use_cache", None)
    model.eval()
    if checkpointing:
        model.gradient_checkpointing_disable()
    cfg.use_cache = True
    try:
        yield model
    finally:
        cfg.use_cache = cached
        if checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        if was_training:
            model.train()


# A checkpoint keeps its copy of best/ two levels down: transformers resumes a
# PEFT checkpoint by loading every folder DIRECTLY inside it that holds adapter
# weights as a separate adapter, in place of the checkpoint's own.
BEST_IN_CHECKPOINT = pathlib.Path("harness") / "best"


def selected_step(adapter_dir):
    """The step an adapter folder's selection.json names, or None."""
    try:
        return json.loads((pathlib.Path(adapter_dir) / "selection.json").read_text(
            encoding="utf-8")).get("step")
    except (OSError, ValueError, AttributeError):
        return None


def swap_in(staged, target):
    """Put the fully written folder `staged` at `target`. A folder cannot be
    renamed over a non-empty one, so the old copy is moved aside first and
    removed last: a kill in between leaves `target` missing, never half
    written, and a resume brings it back from its checkpoint."""
    staged, target = pathlib.Path(staged), pathlib.Path(target)
    old = target.with_name(target.name + ".old")
    if old.exists():
        shutil.rmtree(old)
    if target.exists():
        target.rename(old)
    staged.rename(target)
    if old.exists():
        shutil.rmtree(old)


def copy_in(source, target):
    """A copy of the folder `source` at `target`, staged and swapped in whole."""
    target = pathlib.Path(target)
    staged = target.with_name(target.name + ".saving")
    if staged.exists():
        shutil.rmtree(staged)
    staged.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, staged)
    swap_in(staged, target)


def limited(args):
    """Is this a capped run: fewer train rows than the file holds, or a cap on the steps?"""
    return bool(args.limit) or args.max_steps > 0


def refuse_to_replace(out_dir, args):
    """Stop a fresh start that would replace a run worth keeping, unless --overwrite
    asks for it. A new run writes best/ at its first evaluation and final/ at its
    end. That is right for a second try after a crash. It is wrong for a capped run
    started in the folder of a finished run, or of a full one still under way."""
    if args.overwrite or args.inspect or getattr(args, "resume", False):
        return
    out_dir = pathlib.Path(out_dir)
    if (out_dir / "final" / "adapter_config.json").exists():
        sys.exit("%s holds a finished run (final/). A new run would replace its adapters: "
                 "give this one another --out-dir, or pass --overwrite." % out_dir)
    if limited(args) and (out_dir / "train_config.json").exists():
        try:
            caps = json.loads((out_dir / "train_config.json").read_text(encoding="utf-8")).get("caps")
        except (OSError, ValueError, AttributeError):
            caps = None
        if not caps or not (caps.get("limit") or caps.get("max_steps")):
            sys.exit("%s holds a full run that has not finished (train_config.json). A capped "
                     "run would replace its best/: give this one another --out-dir, or pass "
                     "--overwrite." % out_dir)


def read_history(path):
    """The rows of an eval_history.jsonl. A run killed while appending leaves a last
    line that is cut off: it was never a finished evaluation, and is left out. An
    unparsable row anywhere else is damage, and stops the resume."""
    path = pathlib.Path(path)
    if not path.exists():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    rows = []
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
            row["step"], row["exec_match_pct"]
        except (ValueError, KeyError, TypeError):
            if i == len(lines) - 1:
                print("eval history: the last line is cut off (a run stopped while writing "
                      "it) and is left out", flush=True)
                break
            sys.exit("%s: line %d does not parse, and it is not the last line, so this is not "
                     "a cut-off write. Repair or remove the file before resuming." % (path, i + 1))
        rows.append(row)
    return rows


def chosen_adapter(out_dir, best_step):
    """The adapter the final full-val pass evaluates: best/ when the
    evaluations chose a step, final/ when none ran. The summary reports
    `best_step` beside that pass's number, so best/ must hold that step's
    weights; anything else stops the run here rather than report one step's
    number for another step's weights."""
    out_dir = pathlib.Path(out_dir)
    if best_step is None:
        return out_dir / "final"
    saved = selected_step(out_dir / "best")
    if saved != best_step:
        sys.exit("best/ holds %s, but the evaluations chose step %s. final/ is saved; "
                 "evaluate an adapter by hand with scripts/baseline.py --adapter"
                 % ("no selection" if saved is None else "step %s" % saved, best_step))
    return out_dir / "best"


def _trainer_callback_base():
    from transformers import TrainerCallback
    return TrainerCallback


def make_callbacks(base):
    """Defined against the imported base class so `--help` needs no torch."""

    class HarnessEval(base):
        """Evaluate by generation through the sandbox, and keep the best.

        Selection is on exec-match. The adapter is saved by this callback rather
        than by the Trainer's own checkpointing, which would write optimizer
        state for a metric it cannot see.
        """

        def __init__(self, tok, reg, cases, out_dir, every, max_new_tokens,
                     timeout, wandb_run=None, load_in_4bit=False):
            self.tok, self.reg, self.cases = tok, reg, cases
            self.out_dir, self.every = out_dir, every
            self.max_new_tokens, self.timeout = max_new_tokens, timeout
            self.wandb_run = wandb_run
            self.load_in_4bit = load_in_4bit
            self.best = -1.0
            self.best_step = None
            self.history = []
            self.last_seconds = 0.0

        def on_step_end(self, args, state, control, model=None, **kwargs):
            if self.every and state.global_step % self.every == 0:
                self.run(model, state.global_step)
            return control

        def on_save(self, args, state, control, **kwargs):
            """Keep best/ as it stands inside the checkpoint just written, so a
            resume from that checkpoint has the weights its evaluation history
            names, even if a later evaluation replaced best/ before a kill."""
            best_dir = self.out_dir / "best"
            ckpt = pathlib.Path(args.output_dir) / ("checkpoint-%d" % state.global_step)
            if best_dir.is_dir() and ckpt.is_dir():
                copy_in(best_dir, ckpt / BEST_IN_CHECKPOINT)
            return control

        def on_train_end(self, args, state, control, model=None, **kwargs):
            """The last window competes for best/ too: a run whose length is
            not a multiple of the cadence would otherwise end with steps that
            were trained but never scored, and final/ could never be chosen.
            Not on a pause (`final_eval` is cleared by the GRPO pause
            callback): a paused run continues, and an off-cadence evaluation
            would cost minutes and bend the curve."""
            if not getattr(self, "final_eval", True):
                return control
            if self.every and state.global_step % self.every != 0 and state.global_step > 0:
                self.run(model, state.global_step)
            return control

        def restore(self, upto_step):
            """Rebuild the selection state from this run's eval_history.jsonl
            when training resumes from a checkpoint at `upto_step`: rows after
            it belong to steps that will be trained again and are dropped
            (the file is rewritten without them); the best-so-far is the first
            row with the highest exec-match, the same tie rule `run` applies."""
            path = self.out_dir / "eval_history.jsonl"
            rows = [r for r in read_history(path) if r["step"] <= upto_step]
            staged = path.with_name(path.name + ".partial")
            with staged.open("w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
            staged.replace(path)                  # the old history stays until the new one is whole
            self.history = rows
            self.best, self.best_step = -1.0, None
            for r in rows:
                if r["exec_match_pct"] > self.best:
                    self.best, self.best_step = r["exec_match_pct"], r["step"]
            # best/ must hold the weights of the step this history selects. The
            # eval at step N runs before checkpoint-N is written, so a kill in
            # between leaves a best/ from a step the resumed run will train
            # again: it is set aside (never deleted), and the copy on_save kept
            # inside the checkpoint goes back in its place.
            best_dir = self.out_dir / "best"
            saved = selected_step(best_dir)
            if best_dir.exists() and saved != self.best_step:
                label = "unlabelled" if saved is None else saved
                target = self.out_dir / ("best.orphaned-%s" % label)
                if target.exists():
                    target = self.out_dir / ("best.orphaned-%s.%s" % (
                        label, time.strftime("%Y%m%d-%H%M%S")))
                best_dir.rename(target)
                print("  [resume] best/ was from step %s, not the selected step %s: "
                      "moved to %s" % (saved, self.best_step, target.name), flush=True)
            if self.best_step is not None and not best_dir.exists():
                copy = self.out_dir / ("checkpoint-%d" % upto_step) / BEST_IN_CHECKPOINT
                if selected_step(copy) == self.best_step:
                    copy_in(copy, best_dir)
                    print("  [resume] best/ for step %s put back from %s" % (
                        self.best_step, copy.relative_to(self.out_dir)), flush=True)
                else:
                    print("  [resume] no saved weights for the selected step %s: unless a "
                          "later evaluation beats %s%%, the final pick stops the run"
                          % (self.best_step, self.best), flush=True)
            return rows

        def run(self, model, step):
            t0 = time.time()
            with inference_mode(model):
                records, preds = generate_predictions(
                    model, self.tok, self.cases, self.reg, self.max_new_tokens)
            scored = score(self.cases, preds, timeout=self.timeout)
            n = len(self.cases)
            self.last_seconds = time.time() - t0
            row = {"step": step, "n": n,
                   "exec_match": scored["n_match"],
                   "exec_match_pct": round(100 * scored["n_match"] / n, 2),
                   "valid_pct": round(100 * scored["n_valid"] / n, 2),
                   "parse_failures": sum(1 for r in records if not r["parse_ok"]),
                   "think_leaks": sum(1 for r in records if r["think_leak"]),
                   "output_tokens_mean": round(statistics.fmean(
                       r["output_tokens"] for r in records), 1),
                   "eval_seconds": round(self.last_seconds, 1)}
            self.history.append(row)
            with (self.out_dir / "eval_history.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            better = row["exec_match_pct"] > self.best
            print("  [eval] step %-5s exec-match %5.2f%%  valid %5.2f%%  "
                  "%4.1f tok  %3.0f s%s" % (
                      step, row["exec_match_pct"], row["valid_pct"],
                      row["output_tokens_mean"], row["eval_seconds"],
                      "   <- best" if better else ""), flush=True)
            if self.wandb_run is not None:
                # The step goes in as a field, the way transformers' own
                # WandbCallback logs it: an explicit step= would be rejected
                # as out of order if a trainer log landed at a later
                # internal step first.
                self.wandb_run.log({"val/exec_match_pct": row["exec_match_pct"],
                                    "val/valid_pct": row["valid_pct"],
                                    "val/output_tokens_mean": row["output_tokens_mean"],
                                    "val/parse_failures": row["parse_failures"],
                                    "train/global_step": step})
            if better:
                self.best, self.best_step = row["exec_match_pct"], step
                self.save_best(model, step, row["exec_match_pct"], n)
            return row

        def save_best(self, model, step, value, n):
            """best/ for `step`, written in full beside it and swapped in, with
            its selection.json inside: a best/ folder always holds the weights
            its selection.json names."""
            staged = self.out_dir / "best.saving"
            if staged.exists():
                shutil.rmtree(staged)
            model.save_pretrained(str(staged))
            write_base_marker(staged, self.load_in_4bit)
            (staged / "selection.json").write_text(
                json.dumps({"step": step, "metric": "val exec_match_pct",
                            "value": value, "n": n,
                            "subset_seed": SUBSET_SEED}, indent=1) + "\n",
                encoding="utf-8")
            swap_in(staged, self.out_dir / "best")

    class WallClockGuard(base):
        """No run past ~12 h without sign-off.

        Projected from ten real optimizer steps plus the measured cost of one
        evaluation, because a guess made before the run is not a projection.

        The ten steps are this process's own. On a resume from checkpoint-N
        the Trainer has put N in the state before on_train_begin, so the probe
        is at N + 10 and the projection covers N to the end; a fresh run starts
        at 0 and prints what it always did. An evaluation inside the ten steps
        is taken out of the pace (a paused run can resume just short of one),
        and until this process has timed one, the newest row of the history it
        resumed with prices them.
        """

        def __init__(self, max_hours, evaluator, eval_every, probe_step=10):
            self.max_hours, self.evaluator = max_hours, evaluator
            self.eval_every, self.probe_step = eval_every, probe_step
            self.t0 = None
            self.start_step, self.evals_before = 0, 0

        def on_train_begin(self, args, state, control, **kwargs):
            self.t0 = time.time()
            self.start_step = state.global_step
            self.evals_before = len(self.evaluator.history)
            return control

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step != self.start_step + self.probe_step or not self.max_hours:
                return control
            history = self.evaluator.history
            in_window = sum(r.get("eval_seconds", 0.0) for r in history[self.evals_before:])
            per_step = (time.time() - self.t0 - in_window) / self.probe_step
            steps = state.max_steps - self.start_step
            evals = ((state.max_steps // self.eval_every - self.start_step // self.eval_every)
                     if self.eval_every else 0)
            each = self.evaluator.last_seconds or (
                history[-1].get("eval_seconds", 0.0) if history else 0.0)
            hours = (per_step * steps + evals * each) / 3600
            print("  [guard] %.1f s/step over %d steps + %d evals -> %.1f h projected"
                  % (per_step, steps, evals, hours), flush=True)
            if hours > self.max_hours:
                raise SystemExit(
                    "projected %.1f h exceeds --max-hours %.1f (a run "
                    "over ~12 h needs sign-off).\nRerun with a higher "
                    "--max-hours, fewer --epochs, or a smaller --eval-subset."
                    % (hours, self.max_hours))
            return control

    return HarnessEval, WallClockGuard


# --------------------------------------------------------------------- main

def resolved_targets(lora):
    """PEFT (parameter-efficient fine-tuning) rewrites `all-linear` into the concrete module names it matched, as
    a set. Record them sorted: the expansion is the interesting fact (which
    layer families got adapters), and a set has no JSON (JavaScript Object Notation) type."""
    targets = lora.target_modules
    return sorted(targets) if isinstance(targets, (set, frozenset)) else targets


def stack_versions() -> dict:
    """The exact versions a number was measured under."""
    import torch
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__,
            "python": platform.python_version(), "vim": vim_version(),
            "gpu": torch.cuda.get_device_name(0)}


def full_val_eval(reg, tok, adapter, val_cases, out_dir, *, load_in_4bit, max_new_tokens,
                  timeout, val_path, run_name, condition, wandb_state, training,
                  summary_name):
    """A training run's headline number: the FULL val slice, with `adapter`
    reloaded on the base it was trained against exactly the way
    `baseline.py --adapter` loads it, so this number and the results table
    cannot diverge. Shared by the SFT and GRPO scripts (the GRPO row is judged
    by the same code, 2026-09-12). Writes completions_val.jsonl,
    preds_val.jsonl, exec_val.jsonl and `summary_name` under `out_dir`;
    returns the summary.

    The four are written beside their names and published the way baseline.py
    publishes a pass: the summary already there is taken away first, and the
    new one, which records its files' digests, arrives last. Drivers read the
    summary as "this run is finished", so a rerun stopped part-way must never
    leave new completions beside an old summary.
    """
    import torch
    from peft import PeftModel
    adapter = pathlib.Path(adapter)
    base = load_base(reg, load_in_4bit)      # the base it was trained on
    final_model = PeftModel.from_pretrained(base, str(adapter))
    final_model.eval()
    print("\nfinal evaluation: full val (%d rows) with %s" % (len(val_cases), adapter.name),
          flush=True)
    comp_path, preds_path, exec_path = (out_dir / name for name in (
        "completions_val.jsonl", "preds_val.jsonl", "exec_val.jsonl"))
    summary_path = out_dir / summary_name
    part = lambda p: p.with_name(p.name + ".partial")              # noqa: E731
    with part(comp_path).open("w", encoding="utf-8") as comp:
        records, preds = generate_predictions(
            final_model, tok, val_cases, reg, max_new_tokens,
            lambda rec: comp.write(json.dumps(rec, ensure_ascii=False) + "\n"))
    with part(preds_path).open("w", encoding="utf-8") as fh:
        for cid in sorted(preds):
            fh.write(json.dumps(preds[cid]) + "\n")
    del final_model, base
    torch.cuda.empty_cache()
    scored = score(val_cases, preds, timeout=timeout)
    write_exec_log(str(part(exec_path)), val_cases, scored)

    summary_args = SimpleNamespace(
        split="val", cases=val_path, max_new_tokens=max_new_tokens,
        wandb_state=wandb_state, run_name=run_name, condition=condition,
        adapter=str(adapter), base_quant=base_quant_name(load_in_4bit))
    summary = summarize(val_cases, records, scored, reg, summary_args, stack_versions())
    summary["training"] = training
    summary["files"] = {p.name: file_digest(part(p)) for p in (comp_path, preds_path, exec_path)}
    part(summary_path).write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    publish([comp_path, preds_path, exec_path, summary_path])     # the summary last: it marks the run complete
    return summary


def retire_summary(out_dir, name):
    """Move an earlier run's summary out of the way of a run about to train in its folder.
    Drivers take the summary for "finished", so beside the new run's adapters it would say
    the new run was done until the new run's own final evaluation replaced it. Kept, under
    a time stamp. Returns where it went, or None."""
    path = pathlib.Path(out_dir) / name
    if not path.exists():
        return None
    aside = path.with_name("%s.replaced-%s%s" % (path.stem, time.strftime("%Y%m%d-%H%M%S"), path.suffix))
    path.rename(aside)
    return aside


def build_arg_parser():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="registry name in configs/models.yaml")
    ap.add_argument("--train", default=str(REPO / "data" / "splits" / "train.jsonl"))
    ap.add_argument("--val", default=str(REPO / "data" / "splits" / "val.jsonl"))
    ap.add_argument("--out-dir", default=None, help="default: runs/<model>-sft/")
    ap.add_argument("--epochs", type=float, default=3.0, help="2-3")
    ap.add_argument("--lr", type=float, default=1e-4, help="1e-4 cosine")
    ap.add_argument("--warmup-steps", type=int, default=None,
                    help="default: 3%% of total steps (transformers 5.x dropped "
                         "warmup_ratio, so this is in steps)")
    ap.add_argument("--batch-size", type=int, default=8, help="micro-batch")
    ap.add_argument("--grad-accum", type=int, default=4, help="8 x 4 = 32")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--max-length", type=int, default=1024,
                    help="the configured ceiling; the longest corpus example is 416 tokens, "
                         "so nothing is truncated and batches pad to their own longest")
    ap.add_argument("--eval-every", type=int, default=200, help="optimizer steps")
    ap.add_argument("--eval-subset", type=int, default=250,
                    help="category-proportional val sample for mid-training evals; "
                         "0 or >= len(val) uses all of val")
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--timeout", type=float, default=5.0, help="sandbox seconds per command")
    ap.add_argument("--max-hours", type=float, default=12.0, help="12 h guard; 0 disables")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--wandb", action="store_true", help="log to W&B project vimBot")
    ap.add_argument("--limit", type=int, default=None, help="first N train rows (smoke)")
    ap.add_argument("--max-steps", type=int, default=-1, help="cap optimizer steps (smoke)")
    ap.add_argument("--overwrite", action="store_true",
                    help="start in a folder that holds a finished run, or (for a capped run) "
                         "a full one still under way, and replace its adapters")
    ap.add_argument("--inspect", type=int, default=0, metavar="N",
                    help="print N rendered examples with the tokens that carry "
                         "loss, then exit without training")
    ap.add_argument("--no-eval-at-start", action="store_true",
                    help="skip the step-0 evaluation (it is the wiring check and "
                         "gives the curve its zero-shot origin)")
    ap.add_argument("--load-in-4bit", action="store_true",
                    help="QLoRA: hold the frozen base in NF4 (4-bit, double-quantized, "
                         "bf16 compute) -- needed for the 9B on 24 GB, not for the 4B")
    # [cliff] begin
    ap.add_argument("--adapter", default=None,
                    help="an existing adapter to CONTINUE (SFT round 2); its own config is "
                         "the LoRA recipe. Without it this script is the original train_sft.py")
    ap.add_argument("--base-dtype", choices=("auto", "bf16", "nf4"), default="auto",
                    help="with --adapter: the base to hold the adapter on; auto = the base it "
                         "was trained against (its marker), the way baseline.py resolves it")
    # [cliff] end
    return ap


def show_masked_batch(trainer, tok, n):
    """Print what the model is actually trained on: the text, and the tokens
    that carry loss. This is the check that the answer-only mask is right."""
    batch = next(iter(trainer.get_train_dataloader()))
    ids, labels = batch["input_ids"], batch["labels"]
    print("collated batch: input_ids %s, labels %s" % (tuple(ids.shape), tuple(labels.shape)))
    for i in range(min(n, ids.shape[0])):
        keep = labels[i] != -100
        print("\n--- example %d ---" % (i + 1))
        print("full sequence:\n%s" % tok.decode(ids[i][batch["attention_mask"][i] == 1]))
        print("tokens carrying loss (%d of %d): %r" % (
            int(keep.sum()), int((batch["attention_mask"][i] == 1).sum()),
            tok.decode(ids[i][keep])))
    return 0


def main() -> int:
    args = build_arg_parser().parse_args()
    reg = load_registry(args.model)
    args.run_name = reg["name"] + "-sft" + ("-smoke" if limited(args) else "")
    # [cliff] begin
    adapter = pathlib.Path(args.adapter) if args.adapter else None
    n_restored = None
    if adapter is not None:
        if not (adapter / "adapter_config.json").exists():
            sys.exit("no adapter at %s" % adapter)
        args.run_name = reg["name"] + "-ask-sft" + ("-smoke" if limited(args) else "")   # [ask]
        if args.base_dtype == "auto":
            args.load_in_4bit = resolve_base_quant(adapter)
        else:
            args.load_in_4bit = args.base_dtype == "nf4"
    # [cliff] end
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else REPO / "runs" / args.run_name
    refuse_to_replace(out_dir, args)
    out_dir.mkdir(parents=True, exist_ok=True)
    retired = None if args.inspect else retire_summary(out_dir, "sft_val.json")
    if retired is not None:
        print("an earlier run's sft_val.json is now %s: this run writes its own" % retired.name, flush=True)

    train_cases, val_cases = load_jsonl_set(args.train, args.val)    # one version of the split files
    if args.limit:
        train_cases = train_cases[:args.limit]
    subset = stratified_subset(val_cases, args.eval_subset)
    print("train %d rows, val %d rows (mid-training evals on %d)"
          % (len(train_cases), len(val_cases), len(subset)))

    import torch
    from transformers import AutoTokenizer, TrainerCallback, set_seed
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    set_seed(args.seed)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(reg["hf_id"], revision=reg["revision"])
    model = load_base(reg, args.load_in_4bit)
    # [cliff] begin
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
    # [cliff] end
    base_quant = base_quant_name(args.load_in_4bit)
    print("loaded %s @ %s (%s base) in %.0f s on %s" % (
        reg["hf_id"], reg["revision"][:12], base_quant, time.time() - t0,
        torch.cuda.get_device_name(0)), flush=True)

    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha,
                      lora_dropout=args.lora_dropout, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=reg.get("lora_target_modules", "all-linear"))
    # [cliff] begin
    peft_config = lora
    if adapter is not None:
        # A loaded adapter carries its own LoRA config; TRL refuses a
        # PeftModel plus a peft_config, and the CLI flags are not applied.
        peft_config = None
        acfg = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
        args.lora_r = acfg.get("r", args.lora_r)
        args.lora_alpha = acfg.get("lora_alpha", args.lora_alpha)
        args.lora_dropout = acfg.get("lora_dropout", args.lora_dropout)
        lora = SimpleNamespace(target_modules=acfg.get("target_modules"))
    # [cliff] end

    steps_per_epoch = max(1, len(train_cases) // (args.batch_size * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else int(steps_per_epoch * args.epochs)
    warmup = args.warmup_steps if args.warmup_steps is not None else max(1, round(0.03 * total_steps))

    cfg = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},   # required with PEFT
        max_length=args.max_length,
        packing=False,                     # see decision 5 in the module docstring
        completion_only_loss=True,         # decision 2 -- stated, not inherited
        eval_strategy="no",                # the harness callback is the evaluation
        save_strategy="no",                # the callback saves the adapter it selects
        logging_steps=10,
        report_to="wandb" if args.wandb else "none",
        run_name=args.run_name,
        seed=args.seed,
    )

    train_ds = build_dataset(train_cases, reg)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds,
                         processing_class=tok, peft_config=peft_config)   # [cliff] None with --adapter
    # Adapter weights are fp32 in both paths. PEFT upcasts them on a bf16 base;
    # on a quantized base TRL then casts them back to bf16 (the QLoRA paper's
    # memory saving, ~0.3 GB here). Undone so the 4B and 9B recipes differ in
    # base storage only -- bf16 adapter weights also lose small updates to
    # rounding, which the fp32 path does not.
    for prm in trainer.model.parameters():
        if prm.requires_grad and prm.dtype != torch.float32:
            prm.data = prm.data.float()
    adapter_dtype = str(next(prm.dtype for prm in trainer.model.parameters()
                             if prm.requires_grad))
    # [cliff] begin
    if adapter is not None:
        n_restored = restore_adapter_weights(trainer.model, adapter)
        print("continuing %s: %d adapter tensors restored bit for bit after the trainer's "
              "casts (%s)" % (adapter, n_restored, adapter_dtype), flush=True)
    # [cliff] end

    if args.inspect:
        return show_masked_batch(trainer, tok, args.inspect)

    wandb_run, wandb_state = None, "off"
    if args.wandb:
        import wandb
        mode = wandb_mode()
        wandb_state = "online" if mode == "online" else "offline (no API key)"
        wandb_run = wandb.init(project="vimBot", name=args.run_name, mode=mode,
                               config={"model": reg["name"], "hf_id": reg["hf_id"],
                                       "revision": reg["revision"],
                                       "lora_r": args.lora_r, "lora_alpha": args.lora_alpha,
                                       "lr": args.lr, "epochs": args.epochs,
                                       "effective_batch": args.batch_size * args.grad_accum,
                                       "base": base_quant})

    HarnessEval, WallClockGuard = make_callbacks(TrainerCallback)
    evaluator = HarnessEval(tok, reg, subset, out_dir, args.eval_every,
                            args.max_new_tokens, args.timeout, wandb_run,
                            load_in_4bit=args.load_in_4bit)
    trainer.add_callback(evaluator)
    trainer.add_callback(WallClockGuard(args.max_hours, evaluator, args.eval_every))
    # [cliff] begin
    for stale in (STOP_FILE, PAUSED_MARKER):      # a new attempt starts clean
        (out_dir / stale).unlink(missing_ok=True)
    pause = make_pause_callback(TrainerCallback, out_dir,
                                on_pause=lambda: setattr(evaluator, "final_eval", False))
    pause.install_signal_handlers()
    trainer.add_callback(pause)
    # [cliff] end

    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    targets = resolved_targets(lora)
    print("LoRA r=%d alpha=%d on %s: %.1f M trainable of %.2f B (%.2f%%)"
          % (args.lora_r, args.lora_alpha,
             ", ".join(targets) if isinstance(targets, list) else targets,
             trainable / 1e6, total / 1e9, 100 * trainable / total))
    print("effective batch %d (%d x %d), %d steps/epoch, ~%d total, warmup %d"
          % (args.batch_size * args.grad_accum, args.batch_size, args.grad_accum,
             steps_per_epoch, total_steps, warmup), flush=True)

    (out_dir / "train_config.json").write_text(json.dumps({
        "model": reg["name"], "hf_id": reg["hf_id"], "revision": reg["revision"],
        "chat_template_kwargs": reg.get("chat_template_kwargs", {}),
        "base": {"load_in_4bit": args.load_in_4bit, "quantization": base_quant,
                 "bnb": NF4 if args.load_in_4bit else None,
                 "adapter_dtype": adapter_dtype},
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha,
                 "dropout": args.lora_dropout,
                 "target_modules": targets,
                 "trainable_params": trainable, "total_params": total},
        "optimization": {"lr": args.lr, "schedule": "cosine", "warmup_steps": warmup,
                         "epochs": args.epochs, "micro_batch": args.batch_size,
                         "grad_accum": args.grad_accum,
                         "effective_batch": args.batch_size * args.grad_accum,
                         "max_length": args.max_length, "packing": False,
                         "completion_only_loss": True, "seed": args.seed,
                         "optim": cfg.optim},
        "data": {"train": args.train, "train_rows": len(train_cases),
                 "val": args.val, "val_rows": len(val_cases),
                 "eval_subset": len(subset), "subset_seed": SUBSET_SEED},
        "eval": {"every_steps": args.eval_every, "metric": "val exec_match_pct",
                 "max_new_tokens": args.max_new_tokens, "decoding": "greedy",
                 "sandbox_timeout_s": args.timeout},
        "caps": {"limit": args.limit, "max_steps": args.max_steps if args.max_steps > 0 else None},
        "versions": stack_versions(),
        "run": {"date": datetime.date.today().isoformat(), "host": platform.node(),
                "name": args.run_name, "wandb": wandb_state},
    }, indent=1) + "\n", encoding="utf-8")
    # [cliff] begin
    if adapter is not None:
        cfg_path = out_dir / "train_config.json"
        rec = json.loads(cfg_path.read_text(encoding="utf-8"))
        rec["cliff"] = {"continues_adapter": str(adapter),
                        "adapter_selection": json.loads((adapter / "selection.json").read_text(encoding="utf-8"))
                        if (adapter / "selection.json").exists() else None,
                        "adapter_tensors_restored": n_restored, "base_dtype": args.base_dtype,
                        "lora_from_adapter_config": True,
                        "pause": "STOP file or SIGTERM: stop after the step, no final eval, exit %d"
                                 % PAUSED_RC}
        cfg_path.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    # [cliff] end

    if not args.no_eval_at_start:
        # Step 0 is the wiring check and the curve's origin: it should land on
        # the zero-shot number for this subset.
        print("evaluating before training (step 0)...", flush=True)
        evaluator.run(trainer.model, 0)

    trainer.train()
    # [cliff] begin
    if pause.paused_at is not None:
        info = {"step": pause.paused_at, "reason": pause.requested,
                "best_step": evaluator.best_step, "best_subset_exec_match_pct": evaluator.best,
                "time": datetime.datetime.now().isoformat(timespec="seconds")}
        (out_dir / PAUSED_MARKER).write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
        print("\npaused after step %d (%s): no final/ and no full-val evaluation. A relaunch "
              "restarts the round." % (pause.paused_at, pause.requested), flush=True)
        if wandb_run is not None:
            wandb_run.finish()
        return PAUSED_RC
    # [cliff] end
    trainer.model.save_pretrained(str(out_dir / "final"))
    write_base_marker(out_dir / "final", args.load_in_4bit)
    print("saved final adapter to %s" % (out_dir / "final"))

    # Final number on the FULL val slice, with the best adapter loaded the way
    # baseline.py --adapter loads it, so this run's headline and the results
    # table cannot diverge.
    adapter = chosen_adapter(out_dir, evaluator.best_step)
    del trainer, model
    torch.cuda.empty_cache()
    summary = full_val_eval(
        reg, tok, adapter, val_cases, out_dir, load_in_4bit=args.load_in_4bit,
        max_new_tokens=args.max_new_tokens, timeout=args.timeout, val_path=args.val,
        run_name=args.run_name, condition="ask-sft", wandb_state=wandb_state,   # [ask]
        training={"best_step": evaluator.best_step,
                  "best_subset_exec_match_pct": evaluator.best,
                  "eval_history": evaluator.history},
        summary_name="sft_val.json")

    m = summary["metrics"]
    print("\n%s on full val (%d cases)" % (args.run_name, summary["n"]))
    print("  parse failures  %d   think leaks %d" % (m["parse_failures"], m["think_leaks"]))
    print("  valid           %d  (%.1f%%)" % (m["valid"], m["valid_pct"]))
    print("  exec_match      %d  (%.1f%%)" % (m["exec_match"], m["exec_match_pct"]))
    print("  output tokens   mean %.1f  p50 %s" % (m["output_tokens_mean"], m["output_tokens_p50"]))
    if wandb_run is not None:
        wandb_run.log({"final/%s" % k: v for k, v in m.items() if isinstance(v, (int, float))})
        wandb_run.finish()
    print("\nnext: the test row through the same script as every other row\n"
          "  python scripts/baseline.py --model %s --adapter %s" % (reg["name"], adapter))
    # [cliff] begin
    if args.adapter:
        print("  (stage 1 is judged on final/ by the clarify harness: "   # [ask]
              "scripts/ask_sft/launch.sh runs it)")   # [ask]
    # [cliff] end
    return 0


if __name__ == "__main__":
    sys.exit(main())
