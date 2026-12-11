"""Tests for scripts/train_sft.py's model-free parts.

The training loop needs the weights and the GPU (graphics processing unit) and is exercised by running the
script with --limit/--max-steps. These pin the decisions: what the model is
trained on, which tokens carry loss, how the val subset is drawn, and that the
training-time score and the results-table score share one generation path.
"""

import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import train_sft  # noqa: E402
from prompt import messages_for_case, render_target  # noqa: E402

CASE = {"id": "x-1", "category": "substitute", "tier": "T1", "mode": "ex",
        "instruction": "replace cat with dog everywhere",
        "buffer_before": "cat\n", "buffer_after": "dog\n",
        "gold_command": "%s/cat/dog/g", "cursor": [1, 1]}


def _cases(n, cats=("substitute", "global", "join")):
    return [dict(CASE, id="c-%03d" % i, category=cats[i % len(cats)]) for i in range(n)]


# ------------------------------------------------------------------- data

def test_training_example_is_the_inference_prompt_plus_the_gold_answer():
    """Decision 1: train on exactly what is served. The prompt half must be
    byte-identical to what baseline.generate_predictions sends."""
    pytest.importorskip("datasets")
    ds = train_sft.build_dataset([CASE], {"chat_template_kwargs": {}})
    row = ds[0]
    assert row["prompt"] == messages_for_case(CASE)
    assert row["prompt"][-1]["role"] == "user"       # the answer is not in the prompt
    assert row["completion"] == [
        {"role": "assistant", "content": render_target(CASE["mode"], CASE["gold_command"])}]
    assert row["completion"][0]["content"] == "ex: %s/cat/dog/g"


def test_prompt_completion_shape_is_what_gives_an_exact_loss_mask():
    """Decision 2: TRL (Transformer Reinforcement Learning) tokenizes the two halves separately and concatenates, so
    the answer-only mask cannot drift at the boundary. That path is selected by
    the row having `prompt` and `completion` -- a single `text` field would take
    the other path and train on the buffer too."""
    pytest.importorskip("datasets")
    ds = train_sft.build_dataset([CASE], {"chat_template_kwargs": {}})
    assert set(ds.column_names) >= {"prompt", "completion"}
    assert "text" not in ds.column_names
    assert len(ds[0]["completion"]) == 1


def test_registry_template_flags_ride_on_the_row_not_the_config():
    """TRL reads chat_template_kwargs per example; SFTConfig has no such field.
    An empty dict is dropped -- an all-empty struct column has no Arrow type."""
    pytest.importorskip("datasets")
    with_flags = train_sft.build_dataset(
        [CASE], {"chat_template_kwargs": {"enable_thinking": False}})
    assert with_flags[0]["chat_template_kwargs"] == {"enable_thinking": False}
    without = train_sft.build_dataset([CASE], {"chat_template_kwargs": {}})
    assert "chat_template_kwargs" not in without.column_names


# ----------------------------------------------------------- val subsetting

def test_eval_subset_is_deterministic_and_category_proportional():
    cases = _cases(90)                      # 30 of each of three categories
    a = train_sft.stratified_subset(cases, 30)
    b = train_sft.stratified_subset(cases, 30)
    assert [c["id"] for c in a] == [c["id"] for c in b], "same seed, same rows"
    assert len(a) == 30
    counts = {}
    for c in a:
        counts[c["category"]] = counts.get(c["category"], 0) + 1
    assert set(counts.values()) == {10}, "val's category mix is preserved"


def test_eval_subset_returns_everything_when_it_is_not_smaller():
    cases = _cases(10)
    assert len(train_sft.stratified_subset(cases, 10)) == 10
    assert len(train_sft.stratified_subset(cases, 999)) == 10
    assert len(train_sft.stratified_subset(cases, 0)) == 10      # 0 disables


def test_eval_subset_keeps_a_rare_category_represented():
    cases = _cases(60) + [dict(CASE, id="rare-1", category="misc-ex")]
    picked = train_sft.stratified_subset(cases, 20)
    assert len(picked) == 20


# ------------------------------------------------------- generation context

class FakeModel:
    """Enough of a model to pin the state juggling around generation."""

    def __init__(self, checkpointing=True, training=True):
        self.training = training
        self.is_gradient_checkpointing = checkpointing
        self.config = SimpleNamespace(use_cache=False)
        self.log = []

    def eval(self):
        self.training = False
        self.log.append("eval")

    def train(self):
        self.training = True
        self.log.append("train")

    def gradient_checkpointing_disable(self):
        self.is_gradient_checkpointing = False
        self.log.append("ckpt_off")

    def gradient_checkpointing_enable(self, **kw):
        self.is_gradient_checkpointing = True
        self.log.append("ckpt_on")


def test_inference_mode_enables_the_cache_and_restores_training_state():
    """Gradient checkpointing forces use_cache=False; generating under it
    recomputes the prefix for every token. Both must come back on."""
    m = FakeModel()
    with train_sft.inference_mode(m):
        assert m.training is False
        assert m.config.use_cache is True
        assert m.is_gradient_checkpointing is False
    assert m.training is True
    assert m.config.use_cache is False
    assert m.is_gradient_checkpointing is True
    assert m.log == ["eval", "ckpt_off", "ckpt_on", "train"]


def test_inference_mode_restores_after_an_exception():
    """A failed eval must not leave training running without checkpointing --
    that comes back as an out-of-memory error hundreds of steps later."""
    m = FakeModel()
    with pytest.raises(RuntimeError):
        with train_sft.inference_mode(m):
            raise RuntimeError("sandbox blew up")
    assert m.training is True and m.is_gradient_checkpointing is True
    assert m.config.use_cache is False


def test_inference_mode_handles_a_model_without_checkpointing():
    m = FakeModel(checkpointing=False)
    with train_sft.inference_mode(m):
        assert m.config.use_cache is True
    assert m.log == ["eval", "train"]


# ------------------------------------------------------------- bookkeeping

def test_resolved_targets_sorts_the_set_peft_leaves_behind():
    """`all-linear` is rewritten by PEFT (parameter-efficient fine-tuning) into the modules it matched, as a set:
    no JSON (JavaScript Object Notation) type, and the expansion is the fact worth recording."""
    assert train_sft.resolved_targets(
        SimpleNamespace(target_modules={"v_proj", "q_proj"})) == ["q_proj", "v_proj"]
    assert train_sft.resolved_targets(
        SimpleNamespace(target_modules="all-linear")) == "all-linear"


def test_defaults_are_the_training_plan():
    d = {a.dest: a.default for a in train_sft.build_arg_parser()._actions}
    assert (d["lora_r"], d["lora_alpha"]) == (16, 32)
    assert d["lr"] == 1e-4
    assert d["batch_size"] * d["grad_accum"] == 32      # effective batch 32-64
    assert d["max_length"] == 1024
    assert 2 <= d["epochs"] <= 3
    assert d["max_hours"] == 12.0                       # 12 h hard stop


def test_one_generation_path_shared_with_the_results_table():
    """If this script grows its own generation loop, a training-time score and
    a results-table score stop being comparable."""
    src = (REPO / "scripts" / "train_sft.py").read_text(encoding="utf-8")
    assert "from baseline import" in src and "generate_predictions" in src
    assert "def generate_predictions" not in src
    assert ".generate(" not in src


def test_no_model_ids_outside_the_registry():
    src = (REPO / "scripts" / "train_sft.py").read_text(encoding="utf-8")
    assert "Qwen/" not in src and "hf_id: " not in src
    assert 'reg["hf_id"]' in src


def test_thinking_is_never_re_enabled_here():
    """Non-thinking everywhere, and no script may quietly flip it."""
    src = (REPO / "scripts" / "train_sft.py").read_text(encoding="utf-8")
    assert "enable_thinking\": True" not in src and "enable_thinking=True" not in src


def test_cli_help_needs_no_torch():
    p = subprocess.run([sys.executable, str(REPO / "scripts" / "train_sft.py"), "--help"],
                       capture_output=True, text=True)
    assert p.returncode == 0
    for flag in ("--model", "--inspect", "--eval-subset", "--max-hours"):
        assert flag in p.stdout


# ------------------------------------------------- QLoRA path (2026-09-09)

def test_four_bit_is_opt_in_and_the_recipe_is_otherwise_shared():
    """--load-in-4bit changes how the frozen base is stored and nothing else:
    the defaults the 4B trains with are the defaults the 9B trains with."""
    d = {a.dest: a.default for a in train_sft.build_arg_parser()._actions}
    assert d["load_in_4bit"] is False
    src = (REPO / "scripts" / "train_sft.py").read_text(encoding="utf-8")
    assert "load_base(reg, args.load_in_4bit)" in src        # training and the final reload
    assert "write_base_marker(" in src                        # best/ and final/ both say which base
    assert src.count("write_base_marker(") == 2
    # adapters are fp32 in both paths -- the upcast is unconditional, not gated on 4-bit
    assert "prm.data = prm.data.float()" in src


def test_cli_help_lists_the_qlora_flag():
    p = subprocess.run([sys.executable, str(REPO / "scripts" / "train_sft.py"), "--help"],
                       capture_output=True, text=True)
    assert p.returncode == 0 and "--load-in-4bit" in p.stdout


# ------------------------------------- 12 h guard on a resume (2026-11-25)

# The pattern the GRPO drivers grep the log for (grep -ao); they read the pace as the
# match's second field, so the line's format is part of the guard's contract.
GUARD_LINE = re.compile(r"\[guard\] [0-9.]* s/step.*projected")


class _Clock:
    """Stands in for the time module inside train_sft; the test moves it."""

    def __init__(self):
        self.now = 0.0

    def time(self):
        return self.now


def _guard(monkeypatch, history=(), last_seconds=0.0, max_hours=12.0):
    """The guard on a stub harness holding the two HarnessEval fields it reads. The
    factory takes its base class, so no transformers is needed; eval_every is the GRPO
    trainers' 50."""
    clock = _Clock()
    monkeypatch.setattr(train_sft, "time", clock)
    _, WallClockGuard = train_sft.make_callbacks(object)
    harness = SimpleNamespace(history=list(history), last_seconds=last_seconds)
    return WallClockGuard(max_hours, harness, 50), harness, clock


def _steps(guard, harness, clock, state, to, s_per_step, eval_s=194.0):
    """The Trainer's on_step_end calls up to step `to`. HarnessEval is added before the
    guard, so at each multiple of 50 its evaluation has run, and taken its seconds, by
    the time the guard looks."""
    while state.global_step < to:
        state.global_step += 1
        clock.now += s_per_step
        if state.global_step % 50 == 0:
            clock.now += eval_s
            harness.last_seconds = eval_s
            harness.history.append({"step": state.global_step, "eval_seconds": eval_s})
        guard.on_step_end(None, state, None)


def test_guard_probes_a_fresh_run_at_step_10_and_prints_what_it_always_did(monkeypatch, capsys):
    """Step 0's evaluation runs before trainer.train(), so its 194 s price the 16 to come:
    14.4 s x 818 steps + 16 x 194 s = 4.1 h, the number the guard gave before resumes
    were handled, printed once."""
    guard, harness, clock = _guard(monkeypatch, history=[{"step": 0, "eval_seconds": 194.0}],
                                   last_seconds=194.0)
    state = SimpleNamespace(global_step=0, max_steps=818)
    guard.on_train_begin(None, state, None)
    _steps(guard, harness, clock, state, to=100, s_per_step=14.4)
    assert capsys.readouterr().out == (
        "  [guard] 14.4 s/step over 818 steps + 16 evals -> 4.1 h projected\n")


def test_guard_probes_a_resumed_run_at_its_own_start_plus_10(monkeypatch, capsys):
    """The two-epoch continuations (2026-11-24) resumed at checkpoint-818 of 1,636, and the
    guard waited for global step 10: no line, no stop. Now it probes at 828, paces the ten
    steps this process ran (not 144 s over 828 steps), and prices the 16 evaluations after
    818 at the newest row the resume kept, since this process has timed none yet. The
    continuation reads like a fresh run of its length."""
    kept = [{"step": 750, "eval_seconds": 180.0}, {"step": 800, "eval_seconds": 194.0}]
    guard, harness, clock = _guard(monkeypatch, history=kept)
    state = SimpleNamespace(global_step=818, max_steps=1636)      # what on_train_begin sees
    guard.on_train_begin(None, state, None)
    _steps(guard, harness, clock, state, to=827, s_per_step=14.4)
    assert capsys.readouterr().out == ""
    _steps(guard, harness, clock, state, to=828, s_per_step=14.4)
    out = capsys.readouterr().out
    assert out == "  [guard] 14.4 s/step over 818 steps + 16 evals -> 4.1 h projected\n"
    assert GUARD_LINE.search(out) and out.split()[1] == "14.4"    # grep -o, then awk '{print $2}'
    _steps(guard, harness, clock, state, to=1000, s_per_step=14.4)
    assert capsys.readouterr().out == ""                          # once per process


def test_guard_stops_a_resumed_run_projected_over_max_hours(monkeypatch, capsys):
    """The 12 h guard now reaches a resumed run: at 60 s a step, 818 steps + 16 x 194 s is 14.5 h.
    --max-hours 0 still turns the guard off."""
    kept = [{"step": 800, "eval_seconds": 194.0}]
    guard, harness, clock = _guard(monkeypatch, history=kept)
    state = SimpleNamespace(global_step=818, max_steps=1636)
    guard.on_train_begin(None, state, None)
    with pytest.raises(SystemExit, match=r"projected 14\.5 h exceeds --max-hours 12\.0"):
        _steps(guard, harness, clock, state, to=828, s_per_step=60.0)
    assert GUARD_LINE.search(capsys.readouterr().out)

    guard, harness, clock = _guard(monkeypatch, history=kept, max_hours=0)
    state = SimpleNamespace(global_step=818, max_steps=1636)
    guard.on_train_begin(None, state, None)
    _steps(guard, harness, clock, state, to=900, s_per_step=60.0)
    assert capsys.readouterr().out == ""


def test_guard_takes_an_evaluation_inside_its_window_out_of_the_pace(monkeypatch, capsys):
    """A paused run can resume a few steps short of an evaluation: from checkpoint-845 the
    one at 850 falls inside the ten steps. Its 194 s are not training pace; left in, the
    pace would read 33.8 s/step and the projection 8.3 h, not 4.0 h. And once this process
    has timed an evaluation, that time prices the rest, not the older 120 s the resume
    kept (3.7 h)."""
    guard, harness, clock = _guard(monkeypatch, history=[{"step": 800, "eval_seconds": 120.0}])
    state = SimpleNamespace(global_step=845, max_steps=1636)
    guard.on_train_begin(None, state, None)
    _steps(guard, harness, clock, state, to=855, s_per_step=14.4)
    assert capsys.readouterr().out == (
        "  [guard] 14.4 s/step over 791 steps + 16 evals -> 4.0 h projected\n")


# ------------------------------------------- best/ through a resume (2026-11-30)

class _Saver:
    """Stands in for a PEFT model: save_pretrained writes one weights file, and can die
    part-way through like a killed process."""

    def __init__(self, weights, fail=False):
        self.weights, self.fail = weights, fail

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "adapter_model.safetensors").write_text(self.weights)
        if self.fail:
            raise OSError("killed mid-save")


def _harness(out_dir):
    HarnessEval, _ = train_sft.make_callbacks(object)
    return HarnessEval(None, None, [], out_dir, 50, 192, 5.0)


def _history(out_dir, rows):
    with (out_dir / "eval_history.jsonl").open("w") as fh:
        for step, pct in rows:
            fh.write(json.dumps({"step": step, "exec_match_pct": pct}) + "\n")


def _checkpoint(ev, out_dir, step):
    """What the Trainer leaves at a save, then the harness's on_save."""
    (out_dir / ("checkpoint-%d" % step)).mkdir()
    (out_dir / ("checkpoint-%d" % step) / "adapter_model.safetensors").write_text("trained to %d" % step)
    ev.on_save(SimpleNamespace(output_dir=str(out_dir)), SimpleNamespace(global_step=step), None)


def _adapter_subdirs(ckpt):
    """transformers' own test (Trainer._load_from_checkpoint, 5.x) for a checkpoint that
    holds several adapters: a folder DIRECTLY inside it with adapter weights. Each one is
    loaded as a second adapter, and the checkpoint's own weights are then skipped."""
    return [d.name for d in ckpt.iterdir() if d.is_dir() and (
        (d / "adapter_model.safetensors").is_file() or (d / "adapter_model.bin").is_file())]


def test_the_final_pick_evaluates_best_only_for_the_step_it_reports(tmp_path):
    assert train_sft.chosen_adapter(tmp_path, None) == tmp_path / "final"     # nothing evaluated
    with pytest.raises(SystemExit, match="no selection"):
        train_sft.chosen_adapter(tmp_path, 50)                                  # best/ missing
    (tmp_path / "best").mkdir()
    (tmp_path / "best" / "selection.json").write_text(json.dumps({"step": 100}))
    with pytest.raises(SystemExit, match="step 100, but the evaluations chose step 50"):
        train_sft.chosen_adapter(tmp_path, 50)                                  # another step's weights
    assert train_sft.chosen_adapter(tmp_path, 100) == tmp_path / "best"


def test_best_is_written_beside_and_swapped_in_whole(tmp_path):
    ev = _harness(tmp_path)
    ev.save_best(_Saver("w50"), 50, 46.0, 8)
    ev.save_best(_Saver("w100"), 100, 47.0, 8)
    assert (tmp_path / "best" / "adapter_model.safetensors").read_text() == "w100"
    assert train_sft.selected_step(tmp_path / "best") == 100
    assert json.loads((tmp_path / "best" / "selection.json").read_text())["value"] == 47.0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best"]              # nothing staged is left
    with pytest.raises(OSError):
        ev.save_best(_Saver("w150", fail=True), 150, 48.0, 8)
    # a save that dies part-way leaves the previous best/ whole: weights and selection agree
    assert (tmp_path / "best" / "adapter_model.safetensors").read_text() == "w100"
    assert train_sft.selected_step(tmp_path / "best") == 100


def test_each_checkpoint_keeps_best_where_a_resume_does_not_load_it(tmp_path):
    ev = _harness(tmp_path)
    ev.save_best(_Saver("w50"), 50, 46.0, 8)
    _checkpoint(ev, tmp_path, 100)
    copy = tmp_path / "checkpoint-100" / train_sft.BEST_IN_CHECKPOINT
    assert (copy / "adapter_model.safetensors").read_text() == "w50"
    assert train_sft.selected_step(copy) == 50
    assert _adapter_subdirs(tmp_path / "checkpoint-100") == []
    ev.on_save(SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=150), None)
    assert not (tmp_path / "checkpoint-150").exists()                          # no checkpoint, no copy


def test_resume_puts_back_the_selected_steps_weights_from_the_checkpoint(tmp_path, capsys):
    """The kill the orphan rule exists for: step 100's evaluation replaced best/, then the
    run died before checkpoint-100 was written. The resume from checkpoint-50 selects step
    50 again; without the copy kept in the checkpoint, step 50's weights would be gone."""
    ev = _harness(tmp_path)
    ev.save_best(_Saver("w50"), 50, 46.0, 8)
    _checkpoint(ev, tmp_path, 50)
    ev.save_best(_Saver("w100"), 100, 47.0, 8)
    _history(tmp_path, [(0, 45.2), (50, 46.0), (100, 47.0)])
    again = _harness(tmp_path)
    again.restore(50)
    assert (again.best, again.best_step) == (46.0, 50)
    assert (tmp_path / "best" / "adapter_model.safetensors").read_text() == "w50"
    assert (tmp_path / "best.orphaned-100" / "adapter_model.safetensors").read_text() == "w100"
    assert train_sft.chosen_adapter(tmp_path, again.best_step) == tmp_path / "best"
    assert "best/ for step 50 put back from checkpoint-50/harness/best" in capsys.readouterr().out


def test_resume_without_the_weights_says_so_and_the_final_pick_refuses(tmp_path, capsys):
    ev = _harness(tmp_path)
    ev.save_best(_Saver("w100"), 100, 47.0, 8)
    _history(tmp_path, [(0, 45.2), (50, 46.0), (100, 47.0)])
    ev.restore(50)                         # a checkpoint written before on_save kept a copy
    assert not (tmp_path / "best").exists()
    assert "no saved weights for the selected step 50" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        train_sft.chosen_adapter(tmp_path, ev.best_step)


TRAINERS = ("scripts/train_sft.py", "scripts/cliff_sft/train_sft_cliff.py",
            "scripts/ask_sft/train_sft_ask.py", "scripts/train_grpo.py",
            "scripts/ask_grpo/train_grpo_ask.py", "scripts/train_grpo_gated.py",
            "scripts/grpo_discount/train_grpo_discount.py",
            "scripts/grpo_penalty/train_grpo_penalty.py", "scripts/qlora27b/train_27b.py")


def test_every_trainer_picks_its_final_adapter_through_chosen_adapter():
    for rel in TRAINERS:
        src = (REPO / rel).read_text(encoding="utf-8")
        assert "chosen_adapter(out_dir, " in src, rel
        assert "best_dir.exists() else" not in src and '"best").exists() else' not in src, rel


# ------------------------------- what a new run may replace (2026-11-30)

def _args(**kw):
    return SimpleNamespace(**dict(dict(limit=None, max_steps=-1, overwrite=False, inspect=0), **kw))


def _finished(out_dir):
    (out_dir / "final").mkdir(parents=True)
    (out_dir / "final" / "adapter_config.json").write_text("{}")


def test_a_new_run_does_not_replace_a_finished_one_unasked(tmp_path):
    """A two-step smoke run in the default folder replaced the trained best/ at its
    step-0 evaluation, and final/ when it ended."""
    train_sft.refuse_to_replace(tmp_path, _args())                         # an empty folder: go ahead
    _finished(tmp_path)
    for args in (_args(), _args(limit=40), _args(max_steps=2)):
        with pytest.raises(SystemExit, match=r"holds a finished run \(final/\)"):
            train_sft.refuse_to_replace(tmp_path, args)
    for args in (_args(overwrite=True), _args(inspect=1), _args(resume=True)):
        train_sft.refuse_to_replace(tmp_path, args)


def test_a_capped_run_does_not_start_in_a_full_runs_folder(tmp_path):
    (tmp_path / "train_config.json").write_text(json.dumps({"caps": {"limit": None, "max_steps": None}}))
    train_sft.refuse_to_replace(tmp_path, _args())                         # a second full try after a crash
    with pytest.raises(SystemExit, match="holds a full run that has not finished"):
        train_sft.refuse_to_replace(tmp_path, _args(limit=40))
    (tmp_path / "train_config.json").write_text(json.dumps({"model": "recorded before caps were"}))
    with pytest.raises(SystemExit, match="holds a full run that has not finished"):
        train_sft.refuse_to_replace(tmp_path, _args(max_steps=2))
    (tmp_path / "train_config.json").write_text(json.dumps({"caps": {"limit": 40, "max_steps": 2}}))
    train_sft.refuse_to_replace(tmp_path, _args(max_steps=2))               # one smoke run after another
    assert train_sft.limited(_args(limit=8)) and train_sft.limited(_args(max_steps=1)) and not train_sft.limited(_args())


def test_every_trainer_guards_its_folder_and_names_a_capped_run_apart():
    for rel in TRAINERS[:-1]:
        src = (REPO / rel).read_text(encoding="utf-8")
        assert "    refuse_to_replace(out_dir, args)\n    out_dir.mkdir(parents=True, exist_ok=True)\n" in src, rel
        assert '("-smoke" if limited(args) else "")' in src and '"--overwrite"' in src, rel
        assert '"caps": {"limit": args.limit, "max_steps": args.max_steps if args.max_steps > 0 else None},' in src, rel


# ------------------------------- a history cut off mid-line (2026-11-30)

def test_a_cut_off_last_line_does_not_stop_a_resume(tmp_path, capsys):
    """Every line was parsed before the later steps were dropped, so a history whose
    last write was cut short failed the resume from a good checkpoint."""
    ev = _harness(tmp_path)
    _history(tmp_path, [(0, 40.0), (50, 48.0), (100, 47.0)])
    with (tmp_path / "eval_history.jsonl").open("a") as fh:
        fh.write('{"step": 150, "exec_match_')
    ev.restore(100)
    assert [r["step"] for r in ev.history] == [0, 50, 100] and (ev.best, ev.best_step) == (48.0, 50)
    assert "the last line is cut off" in capsys.readouterr().out
    assert [json.loads(l)["step"] for l in (tmp_path / "eval_history.jsonl").read_text().splitlines()] == [0, 50, 100]
    assert not (tmp_path / "eval_history.jsonl.partial").exists()


def test_damage_inside_the_history_stops_the_resume_and_leaves_the_file(tmp_path):
    (tmp_path / "eval_history.jsonl").write_text('{"step": 0, "exec_match_pct": 40.0}\n{"step": 5\n'
                                                 '{"step": 100, "exec_match_pct": 47.0}\n')
    before = (tmp_path / "eval_history.jsonl").read_bytes()
    with pytest.raises(SystemExit, match="line 2 does not parse"):
        _harness(tmp_path).restore(100)
    assert (tmp_path / "eval_history.jsonl").read_bytes() == before
    assert train_sft.read_history(tmp_path / "missing.jsonl") == []


# ------------------------------------------- the final evaluation's files

OLD_PASS = {"completions_val.jsonl": "old completions\n", "preds_val.jsonl": "old preds\n",
            "exec_val.jsonl": "old exec\n", "sft_val.json": '{"old": true}\n'}


def _stub_final_eval(monkeypatch, stop_after=None):
    """full_val_eval with the model, the sandbox and the stack stubbed: every case answers
    its gold command; `stop_after` cases in, the generation is killed."""
    import types
    peft = types.ModuleType("peft")
    peft.PeftModel = types.SimpleNamespace(from_pretrained=lambda base, path: types.SimpleNamespace(eval=lambda: None))
    monkeypatch.setitem(sys.modules, "peft", peft)
    monkeypatch.setattr(train_sft, "load_base", lambda reg, four_bit: object())

    def generate(model, tok, cases, reg, max_new_tokens, on_record):
        records, preds = [], {}
        for n, case in enumerate(cases):
            if n == stop_after:
                raise KeyboardInterrupt("killed while generating")
            records.append({"id": case["id"], "completion": "ex: " + case["gold_command"]})
            on_record(records[-1])
            preds[case["id"]] = {"id": case["id"], "command": case["gold_command"], "mode": "ex"}
        return records, preds

    def exec_log(path, cases, scored):
        Path(path).write_text("".join(json.dumps({"id": c["id"]}) + "\n" for c in cases))
    monkeypatch.setattr(train_sft, "generate_predictions", generate)
    monkeypatch.setattr(train_sft, "score", lambda cases, preds, timeout: {"per_case": {}})
    monkeypatch.setattr(train_sft, "write_exec_log", exec_log)
    monkeypatch.setattr(train_sft, "summarize", lambda cases, records, scored, reg, args, versions: {"n": len(cases)})
    monkeypatch.setattr(train_sft, "stack_versions", lambda: {})


def _final_eval(out_dir):
    return train_sft.full_val_eval({"name": "m"}, None, out_dir / "adapter", _cases(3), out_dir,
                                   load_in_4bit=False, max_new_tokens=8, timeout=1.0, val_path="val.jsonl",
                                   run_name="r", condition="sft", wandb_state="off", training={},
                                   summary_name="sft_val.json")


def _old_pass(out_dir):
    for name, text in OLD_PASS.items():
        (out_dir / name).write_text(text)


def test_the_final_evaluation_publishes_its_files_with_the_summary_last(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import baseline
    _old_pass(tmp_path)
    _stub_final_eval(monkeypatch)
    summary = _final_eval(tmp_path)
    assert json.loads((tmp_path / "sft_val.json").read_text()) == summary
    assert baseline.generation_problem(tmp_path / "sft_val.json") is None     # these are the summary's files
    assert len((tmp_path / "completions_val.jsonl").read_text().splitlines()) == 3
    assert not list(tmp_path.glob("*.partial"))


def test_a_rerun_killed_while_generating_leaves_the_earlier_pass_whole(tmp_path, monkeypatch):
    """completions_val.jsonl was truncated and rewritten in place while the old summary
    still marked the run finished: a kill left partial completions beside the old score."""
    pytest.importorskip("torch")
    _old_pass(tmp_path)
    _stub_final_eval(monkeypatch, stop_after=2)
    with pytest.raises(KeyboardInterrupt):
        _final_eval(tmp_path)
    assert {n: (tmp_path / n).read_text() for n in OLD_PASS} == OLD_PASS


def test_a_rerun_killed_while_publishing_leaves_no_summary(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    _old_pass(tmp_path)
    _stub_final_eval(monkeypatch)
    real, moved = Path.replace, []

    def replace(self, target):
        moved.append(self.name)
        if len(moved) == 2:
            raise KeyboardInterrupt("killed between two moves")
        return real(self, target)
    monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(KeyboardInterrupt):
        _final_eval(tmp_path)
    assert not (tmp_path / "sft_val.json").exists()                  # no summary: a driver runs it again
    assert (tmp_path / "completions_val.jsonl").read_text() != OLD_PASS["completions_val.jsonl"]
    monkeypatch.setattr(Path, "replace", real)
    _final_eval(tmp_path)                                            # the rerun finishes the job
    assert (tmp_path / "sft_val.json").exists() and not list(tmp_path.glob("*.partial"))


def test_a_run_about_to_train_moves_an_earlier_summary_aside(tmp_path):
    """Beside a new run's adapters, the finished run's summary said "done" for the whole of
    the new run, and a driver skipped the folder after any interruption."""
    (tmp_path / "sft_val.json").write_text('{"old": true}')
    aside = train_sft.retire_summary(tmp_path, "sft_val.json")
    assert not (tmp_path / "sft_val.json").exists() and aside.read_text() == '{"old": true}'
    assert aside.name.startswith("sft_val.replaced-") and aside.suffix == ".json"
    assert train_sft.retire_summary(tmp_path, "sft_val.json") is None


def test_every_trainer_moves_an_earlier_summary_aside_before_it_trains():
    for rel, name in (("scripts/train_sft.py", "sft_val.json"), ("scripts/cliff_sft/train_sft_cliff.py", "sft_val.json"),
                      ("scripts/ask_sft/train_sft_ask.py", "sft_val.json"), ("scripts/train_grpo.py", "grpo_val.json"),
                      ("scripts/train_grpo_gated.py", "grpo_val.json"), ("scripts/ask_grpo/train_grpo_ask.py", "grpo_val.json"),
                      ("scripts/grpo_discount/train_grpo_discount.py", "grpo_val.json"),
                      ("scripts/grpo_penalty/train_grpo_penalty.py", "grpo_val.json")):
        src = (REPO / rel).read_text(encoding="utf-8")
        retire = src.index('retire_summary(out_dir, "%s")' % name)
        assert retire < src.index("trainer.train("), rel


# ------------------------------------------- one version of the split files

TRAINERS = ("scripts/train_sft.py", "scripts/cliff_sft/train_sft_cliff.py", "scripts/ask_sft/train_sft_ask.py",
            "scripts/train_grpo.py", "scripts/ask_grpo/train_grpo_ask.py", "scripts/train_grpo_gated.py",
            "scripts/grpo_discount/train_grpo_discount.py", "scripts/grpo_penalty/train_grpo_penalty.py")


def test_every_trainer_reads_train_and_val_as_one_set():
    for rel in TRAINERS:
        src = (REPO / rel).read_text(encoding="utf-8")
        assert "train_cases, val_cases = load_jsonl_set(args.train, args.val)" in src, rel
        assert "load_jsonl(args.train)" not in src and "load_jsonl(args.val)" not in src, rel
