"""CPU tests for scripts/grpo_penalty (the wrong-answer penalty): `pytest scripts/grpo_penalty`.

The shift by hand; the trainer copy's drift guard, line for line and by behaviour; the penalty
through TRL's real GRPO loop on a tiny random model; the collapse guard; the gate; the rule that
picks the base; the driver's commands, its wait for the discount run and its pause and resume
paths on stubs; the report's meanings. No GPU, and no row of any dataset.
"""
import importlib.util
import json
import pathlib
import re
import statistics
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
CKPT = REPO / "scripts" / "checkpoints.py"       # what the driver asks whether a checkpoint can be resumed from


def safetensors(payload=b"\0\0\0\0"):
    """A whole, tiny safetensors file: the checkpoint test reads the header and the length."""
    head = json.dumps({"w": {"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]}}).encode()
    return len(head).to_bytes(8, "little") + head + payload


def torch_archive():
    """A whole zip archive laid out the way torch.save writes one (made-up contents)."""
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("archive/data.pkl", b"made-up")
    return buf.getvalue()


def sh_checkpoint(path):
    """Shell lines that write a checkpoint the trainers accept: the adapter, its config and
    the training state, then trainer_state.json, the file transformers writes last."""
    esc = lambda data: "".join("\\x%02x" % b for b in data)          # noqa: E731
    lines = ["printf '%%b' '%s' > %s/adapter_model.safetensors" % (esc(safetensors()), path),
             "echo '{}' > %s/adapter_config.json" % path]
    lines += ["printf '%%b' '%s' > %s/%s" % (esc(torch_archive()), path, name)
              for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth")]
    lines.append("echo '{\"global_step\": %d}' > %s/trainer_state.json" % (int(path.split("-")[-1]), path))
    return "\n".join(lines)
DISCOUNT = REPO / "scripts" / "grpo_discount"
for p in (REPO / "src", REPO / "scripts", DISCOUNT, HERE):
    sys.path.insert(0, str(p))
LOCAL = (REPO / "data" / "splits" / "val.jsonl").exists() and (REPO / "runs" / "grpo_opd_2026-11-04").exists()
local_only = pytest.mark.skipif(not LOCAL, reason="the splits and the control rounds are local-only")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = load("grpo_penalty_penalty_t", HERE / "penalty.py")
G = load("grpo_penalty_gate_t", HERE / "gate.py")
CH = load("grpo_penalty_choose_t", HERE / "choose.py")
DRIVER = (HERE / "run.sh").read_text(encoding="utf-8")
DISCOUNT_DRIVER = (DISCOUNT / "run.sh").read_text(encoding="utf-8")
ORIGINAL = DISCOUNT / "train_grpo_discount.py"
COPY = HERE / "train_grpo_penalty.py"
CODE = ("penalty.py", "gate.py", "choose.py", "report.py", "run.sh", "launch.sh", "pause.sh", "train_grpo_penalty.py",
        "test_grpo_penalty.py")
EOS = 7


def _assistant(text):
    return [{"role": "assistant", "content": text}]


# ------------------------------------------------------------ the shift

def test_shift_by_hand():
    ids = ["a"] * 4 + ["b"] * 4 + ["c"] * 4
    states = ["valid_wrong"] * 4 + ["match", "match", "invalid", "valid_wrong"] + ["match"] * 4
    rewards = [0.1] * 4 + [1.2, 1.2, 0.0, 0.1] + [1.2] * 4
    mean, std = statistics.fmean(rewards), statistics.stdev(rewards)
    shifts, stats = P.penalty_shifts(ids, states, rewards, 4, 0.5)
    want = 0.5 * (0.1 - mean) / (std + 1e-4)
    assert shifts[:4] == pytest.approx([want] * 4) and want < 0          # the group with no right answer
    assert shifts[4:] == [0.0] * 8                                       # a mixed and an all-right group: untouched
    assert stats["groups"] == 3 and stats["penalized_groups"] == 1 and stats["mean_shift"] == pytest.approx(want)
    assert stats["batch_mean"] == pytest.approx(mean) and stats["batch_std"] == pytest.approx(std)
    double, _ = P.penalty_shifts(ids, states, rewards, 4, 1.0)
    assert double[0] == pytest.approx(2 * want)                          # linear in the strength


def test_no_strength_no_shift_and_a_wrong_group_is_never_pushed_up():
    ids, states = ["a"] * 2 + ["b"] * 2, ["valid_wrong"] * 2 + ["invalid"] * 2
    rewards = [0.1, 0.1, 0.0, 0.0]                                       # every group wrong: a's mean is above the batch's
    shifts, stats = P.penalty_shifts(ids, states, rewards, 2, 0.5)
    assert shifts[:2] == [0.0, 0.0] and shifts[2] == shifts[3] < 0 and stats["penalized_groups"] == 1
    assert P.penalty_shifts(ids, states, rewards, 2, 0)[0] == [0.0] * 4
    flat, stats = P.penalty_shifts(ids, ["invalid"] * 4, [0.0] * 4, 2, 0.5)   # identical rewards: nothing to say
    assert flat == [0.0] * 4 and stats["penalized_groups"] == 0 and stats["mean_shift"] == 0.0


def test_groups_are_trls_consecutive_runs_and_anything_else_is_refused():
    with pytest.raises(ValueError, match="not one prompt's samples"):
        P.penalty_shifts(["a", "b", "a", "b"], ["invalid"] * 4, [0.0] * 4, 2, 0.5)
    with pytest.raises(ValueError, match="whole groups"):
        P.penalty_shifts(["a"] * 3, ["invalid"] * 3, [0.0] * 3, 2, 0.5)
    with pytest.raises(ValueError):
        P.penalty_shifts(["a"] * 2, ["invalid"], [0.0] * 2, 2, 0.5)
    with pytest.raises(ValueError):
        P.penalty_shifts(["a"] * 2, ["invalid"] * 2, [0.0] * 2, 2, -1)


def test_collapsed_means_down_and_staying_down():
    h = lambda *v: [{"step": 50 * i, "exec_match_pct": x} for i, x in enumerate(v)]  # noqa: E731
    assert P.collapsed(h(50.0, 41.0, 42.0), 8, 2)                        # two in a row, 8 or more below step 0
    assert not P.collapsed(h(50.0, 41.0, 43.0), 8, 2)                    # the second one is only 7 below
    assert not P.collapsed(h(50.0, 30.0), 8, 2)                          # one evaluation is not two
    assert not P.collapsed(h(50.0, 30.0, 30.0, 49.0), 8, 2)              # it came back
    assert P.collapsed(h(50.0, 49.0, 30.0, 30.0), 8, 2)
    assert not P.collapsed(h(50.0, 30.0, 30.0), 0, 2)                    # switched off
    assert not P.collapsed([{"step": 50, "exec_match_pct": 1.0}, {"step": 100, "exec_match_pct": 1.0}], 8, 2)
    # the control rounds of 2026-11-04 would never have been stopped: their lowest subset numbers
    assert not P.collapsed(h(50.4, 46.8, 47.6, 46.8), 8, 2) and not P.collapsed(h(52.0, 50.8, 51.2), 8, 2)


# ------------------------------------------------------------ the trainer copy

def _unmarked(text):
    out, inside = [], False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("# [penalty] begin"):
            inside = True
            continue
        if s.startswith("# [penalty] end"):
            inside = False
            continue
        if inside or "[penalty]" in line:
            continue
        out.append(line)
    return out


def test_every_change_to_the_discount_trainer_is_marked():
    """With the marked lines taken out, the copy IS the discount trainer, line for line: nothing of
    the original was rewritten, only added to."""
    assert _unmarked(COPY.read_text(encoding="utf-8")) == ORIGINAL.read_text(encoding="utf-8").splitlines()


def test_the_copy_declares_itself():
    src = COPY.read_text(encoding="utf-8")
    assert "a copy of `scripts/grpo_discount/train_grpo_discount.py`" in src
    assert src.count("[penalty]") >= 20 and "Qwen" + "/" not in src


@pytest.fixture(scope="module")
def trainers():
    return load("train_grpo_discount_pt", ORIGINAL), load("train_grpo_penalty_t", COPY)


def test_cli_adds_three_options_and_keeps_every_default(trainers):
    disc, T = trainers
    orig = {a.dest: a.default for a in disc.build_arg_parser()._actions}
    copy = {a.dest: a.default for a in T.build_arg_parser()._actions}
    assert set(copy) - set(orig) == {"wrong_penalty", "collapse_drop", "collapse_evals"}
    assert (copy["wrong_penalty"], copy["collapse_drop"], copy["collapse_evals"]) == (0.0, 0.0, 2)
    for dest, default in orig.items():
        assert copy[dest] == default, dest
    for name in ("REWARD_STATES", "REWARD_MATCH", "REWARD_VALID_WRONG", "BREVITY_BONUS", "TIMEOUT_RETRIES",
                 "CHECKPOINT_COMPLETE", "STOP_FILE", "PAUSED_MARKER", "PAUSED_RC"):
        assert getattr(T, name) == getattr(disc, name), name


def _batch():
    completions = [_assistant("keys: dw")] * 3 + [_assistant("ex: %d")] + [_assistant("ex: %d")] * 4
    return dict(prompts=[None] * 8, completions=completions,
                completion_ids=[[1, 2, EOS]] * 8, id=["a"] * 4 + ["b"] * 4, buffer_before=["x\n"] * 8,
                buffer_after=["y\n"] * 8, cursor=[[1, 1]] * 8)


def test_the_rewards_are_the_discount_trainers_and_the_batch_is_left_for_the_trainer(trainers, monkeypatch):
    disc, T = trainers
    fake = lambda case, mode, command, timeout: "match" if mode == "keys" else "valid_wrong"  # noqa: E731
    monkeypatch.setattr(disc, "execution_state", fake)
    monkeypatch.setattr(T, "execution_state", fake)
    for alpha in (0.0, 0.5):
        fn = T.make_reward(EOS, 192, 5.0, 2, match_discount=alpha)
        assert fn.last_batch is None
        got = fn(**_batch())
        assert got == disc.make_reward(EOS, 192, 5.0, 2, match_discount=alpha)(**_batch())   # the penalty is not a reward
        assert fn.last_batch == {"ids": ["a"] * 4 + ["b"] * 4, "rewards": got,
                                 "states": ["match"] * 3 + ["valid_wrong"] * 5}


def test_settings_the_penalty_is_not_defined_for_are_refused_at_startup():
    src = COPY.read_text(encoding="utf-8")
    assert 'if args.wrong_penalty and args.scale_rewards != "batch":' in src
    assert '"--wrong-penalty must be 0 or more"' in src
    assert "trainer_class = penalty_trainer_class(trainer_class, reward_fn, args.wrong_penalty)" in src


# ------------------------------------------------------------ through TRL's own loop

PLAN = {"r0": ["valid_wrong"] * 4,                               # no right answer, all valid
        "r1": ["match", "match", "invalid", "valid_wrong"],     # mixed
        "r2": ["match"] * 4,                                    # all right
        "r3": ["invalid"] * 4}                                  # no right answer, all invalid


def _tiny_run(T, tmp_path, strength):
    """Two optimizer steps of TRL's GRPOTrainer on a tiny random Qwen3.5, CPU, with scripted verdicts.
    Returns the trainer and, per generation batch, what the batch was scored as and trained on."""
    torch = pytest.importorskip("torch")
    trl = pytest.importorskip("trl")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from baseline import load_registry
    reg = load_registry("qwen3.5-4b")
    try:
        tok = AutoTokenizer.from_pretrained(reg["hf_id"], revision=reg["revision"], local_files_only=True)
    except Exception as exc:                                       # a clone with no model cache
        pytest.skip("the registry tokenizer is not cached here: %s" % type(exc).__name__)
    cfg = Qwen3_5TextConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                            num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                            layer_types=["full_attention", "full_attention"], full_attention_interval=1,
                            tie_word_embeddings=False, pad_token_id=tok.pad_token_id)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    cases = [{"id": i, "category": "c", "instruction": "do " + i, "mode": "ex", "buffer_before": "a\n",
              "buffer_after": "b\n", "cursor": [1, 1]} for i in PLAN]
    seen, count = {"n": 0}, {}

    def classify(completion, ids, eos_id):                         # every completion parses, as a distinct command
        seen["n"] += 1
        return None, "ex", "cmd%d" % seen["n"], 3

    def state(case, mode, command, timeout):
        count[case["id"]] = count.get(case["id"], 0) + 1
        return PLAN[case["id"]][(count[case["id"]] - 1) % 4]

    T.classify, T.execution_state = classify, state
    reward_fn = T.make_reward(tok.eos_token_id, 192, 5.0, 1)
    base = trl.GRPOTrainer if strength is None else T.penalty_trainer_class(trl.GRPOTrainer, reward_fn, strength)
    batches = []

    class Spy(base):
        def _generate_and_score_completions(self, inputs):
            out = super()._generate_and_score_completions(inputs)
            batches.append({"trained": out["advantages"].tolist(), "log": list(self._logs["advantages"]),
                            "column": list(self._logs["extra"].get("penalty", [])),
                            "rewards": list(self._logs["rewards"]["executor_reward"]),
                            "states": list(self._logs["extra"]["state"])})
            return out

    args = trl.GRPOConfig(output_dir=str(tmp_path), max_steps=2, per_device_train_batch_size=4,
                          gradient_accumulation_steps=2, num_generations=4, max_completion_length=4, temperature=1.0,
                          top_p=1.0, top_k=0, learning_rate=1e-3, beta=0.0, loss_type="dapo", scale_rewards="batch",
                          num_iterations=1, bf16=False, use_cpu=True, report_to="none", save_strategy="no",
                          logging_steps=1, seed=0, log_completions=True, num_completions_to_print=0,
                          remove_unused_columns=False, chat_template_kwargs=reg.get("chat_template_kwargs") or None)
    torch.manual_seed(0)
    trainer = Spy(model=model, reward_funcs=[reward_fn], args=args, train_dataset=T.build_dataset(cases),
                  processing_class=tok)
    trainer.train()
    return trainer, batches


def _standard(rewards, g=4):
    sd = statistics.stdev(rewards) + 1e-4
    out = []
    for start in range(0, len(rewards), g):
        mean = statistics.fmean(rewards[start:start + g])
        out += [(r - mean) / sd for r in rewards[start:start + g]]
    return out


def test_through_trls_own_loop_only_groups_with_no_right_answer_move(trainers, tmp_path):
    _, T = trainers
    saved = T.classify, T.execution_state
    try:
        _, plain = _tiny_run(T, tmp_path / "plain", None)
        _, zero = _tiny_run(T, tmp_path / "zero", 0.0)
        trainer, half = _tiny_run(T, tmp_path / "half", 0.5)
    finally:
        T.classify, T.execution_state = saved
    assert len(plain) == len(zero) == len(half) == 2 and len(half[0]["trained"]) == 8
    penalized = 0
    for a, z, b in zip(plain, zero, half):
        assert a["states"] == b["states"] and a["rewards"] == b["rewards"]            # the same batch in every run
        assert z["trained"] == a["trained"]                                           # strength 0 is TRL exactly
        assert a["trained"] == pytest.approx(_standard(a["rewards"]), abs=1e-4)       # and TRL is the formula
        shifts, _ = P.penalty_shifts(["g%d" % (i // 4) for i in range(8)], b["states"], b["rewards"], 4, 0.5)
        assert b["trained"] == pytest.approx([x + s for x, s in zip(a["trained"], shifts)], abs=1e-5)
        for i in range(8):
            group = b["states"][4 * (i // 4):4 * (i // 4) + 4]
            if "match" in group:
                assert b["trained"][i] == a["trained"][i]                             # untouched, to the bit
            else:
                assert b["trained"][i] < a["trained"][i]                              # pushed down
                penalized += 1
        assert b["log"] == b["trained"]                                               # the trail shows what was trained on
        assert b["column"] == pytest.approx(shifts, abs=1e-9)
    assert penalized == 8                                                             # r0 and r3, four samples each
    logged = [r for r in trainer.state.log_history if "penalty/groups" in r]
    assert [r["penalty/groups"] for r in logged] == [0.5, 0.5] and all(r["penalty/shift"] < 0 for r in logged)
    pq = pytest.importorskip("pyarrow.parquet")
    files = sorted((tmp_path / "half" / "completions").glob("*.parquet"))
    rows = pq.read_table(str(files[-1])).to_pylist()
    assert [r["advantage"] for r in rows] == pytest.approx(half[-1]["trained"], abs=1e-6)
    problems, stats = G.check_batch(rows, 4, 0.5)                                     # and the gate reads it the same way
    assert problems == [] and stats["groups_penalized"] == 1 and stats["completions_penalized"] == 4


def test_the_collapse_guard_stops_the_round_once_and_leaves_a_marker(trainers, tmp_path):
    _, T = trainers

    class Base:
        pass

    class Box:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    evaluator = Box(history=[{"step": 0, "exec_match_pct": 50.0}, {"step": 50, "exec_match_pct": 41.0}])
    said = []
    guard = T.make_collapse_guard(Base, evaluator, 8.0, 2, tmp_path, log=lambda *a, **k: said.append(a[0]))
    control = Box(should_training_stop=False)
    guard.on_step_end(None, Box(global_step=50), control)
    assert not control.should_training_stop and guard.stopped_at is None            # one low evaluation
    evaluator.history.append({"step": 100, "exec_match_pct": 40.0})
    guard.on_step_end(None, Box(global_step=100), control)
    assert control.should_training_stop and guard.stopped_at == 100
    marker = json.loads((tmp_path / T.STOPPED_EARLY).read_text())
    assert marker["step"] == 100 and marker["history"][-1] == [100, 40.0] and "[collapse]" in said[0]
    guard.on_step_end(None, Box(global_step=101), control)
    assert guard.stopped_at == 100 and len(said) == 1                                # it speaks once


# ------------------------------------------------------------ the gate

def _logged(strength, groups, alpha=0.0, shift=True, bend=None, column=True):
    """Rows as the penalty trainer logs them: rewards (discounted by alpha), TRL's advantages,
    and the shift for groups with no match."""
    rows = []
    for g, states in enumerate(groups):
        k = states.count("match")
        for n, state in enumerate(states):
            r = {"match": 1.2 - 0.001 * n, "valid_wrong": 0.1}.get(state, 0.0)
            if state == "match" and alpha:
                r = r / k ** alpha
            rows.append({"step": 5, "prompt": "p%d" % g, "state": state, "executor_reward": r})
    rewards = [r["executor_reward"] for r in rows]
    mean, sd = statistics.fmean(rewards), statistics.stdev(rewards) + 1e-4
    for g, states in enumerate(groups):
        members = [r for r in rows if r["prompt"] == "p%d" % g]
        gm = statistics.fmean(r["executor_reward"] for r in members)
        s = min(0.0, strength * (gm - mean) / sd) if "match" not in states and shift else 0.0
        for r in members:
            r["advantage"] = (r["executor_reward"] - gm) / sd + s
            if column:
                r["penalty"] = s
    if bend is not None:
        rows[bend[0]]["advantage"] += bend[1]
    return rows


GROUPS = [["match", "match", "match", "invalid"], ["valid_wrong", "valid_wrong", "invalid", "parse"],
          ["match"] * 4, ["invalid"] * 4]


def test_gate_accepts_the_penalty_and_refuses_its_absence():
    problems, stats = G.check_batch(_logged(0.5, GROUPS), 4, 0.5)
    assert problems == [] and stats["groups_penalized"] == 2 and stats["completions_penalized"] == 8
    assert stats["groups_with_no_match"] == 2 and stats["advantages_reproduced"] == 16
    problems, _ = G.check_batch(_logged(0.5, GROUPS, shift=False), 4, 0.5)            # configured, not applied
    assert len(problems) == 16                                                         # 8 samples, each wrong twice:
    assert sum("advantage" in p for p in problems) == 8 and sum("penalty column" in p for p in problems) == 8
    assert G.check_batch(_logged(0.5, GROUPS, alpha=0.5), 4, 0.5, alpha=0.5)[0] == []  # on top of the discount
    assert G.check_batch(_logged(0.5, GROUPS, alpha=0.5), 4, 0.5, alpha=0.0)[0] != []  # the wrong reward is seen


def test_gate_refuses_a_shift_where_a_right_answer_exists_and_a_missing_column():
    problems, _ = G.check_batch(_logged(0.5, GROUPS, bend=(0, -0.3)), 4, 0.5)          # a mixed group was moved
    assert len(problems) == 1 and "3 matches in the group" in problems[0]
    problems, _ = G.check_batch(_logged(0.5, GROUPS, bend=(8, -0.3)), 4, 0.5)          # an all-right group was moved
    assert len(problems) == 1
    problems, _ = G.check_batch(_logged(0.5, GROUPS, column=False), 4, 0.5)
    assert problems and all("penalty column" in p for p in problems)


def _check_folder(tmp_path, strength, groups, alpha=0.0, shift=True, summary=True, cfg_strength=None):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    (tmp_path / "completions").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(_logged(strength, groups, alpha=alpha, shift=shift)),
                   str(tmp_path / "completions" / "completions_00005.parquet"))
    (tmp_path / "train_config.json").write_text(json.dumps({
        "grpo": {"num_generations": 4},
        "reward": {"match": 1.0, "valid_wrong": 0.1, "brevity_bonus": "0.2 * (1 - tokens / len_cap), match only",
                   "match_discount": {"alpha": alpha}},
        "wrong_penalty": {"strength": strength if cfg_strength is None else cfg_strength}}))
    if summary:
        (tmp_path / "grpo_val.json").write_text("{}")
    return tmp_path


def test_gate_judges_a_folder(tmp_path):
    assert G.judge(_check_folder(tmp_path / "ok", 0.5, GROUPS), 0.5, 0.0)["pass"]
    assert G.judge(_check_folder(tmp_path / "stacked", 0.5, GROUPS, alpha=0.5), 0.5, 0.5)["pass"]
    plain = G.judge(_check_folder(tmp_path / "plain", 0.5, GROUPS, shift=False), 0.5, 0.0)
    assert not plain["pass"] and not plain["checks"]["rewards_and_advantages"]
    recipe = G.judge(_check_folder(tmp_path / "recipe", 0.5, GROUPS, cfg_strength=0.25), 0.5, 0.0)
    assert not recipe["pass"] and not recipe["checks"]["recipe"]
    idle = G.judge(_check_folder(tmp_path / "idle", 0.5, [["match"] * 4, ["match", "invalid", "invalid", "parse"]]), 0.5, 0.0)
    assert not idle["pass"] and not idle["checks"]["penalty_exercised"]              # no group with no right answer
    short = G.judge(_check_folder(tmp_path / "short", 0.5, GROUPS, summary=False), 0.5, 0.0)
    assert not short["pass"] and not short["checks"]["full_path_ran"]
    assert not G.judge(tmp_path / "nothing", 0.5, 0.0)["pass"]
    out = tmp_path / "gate.json"
    assert G.main([str(tmp_path / "ok"), "--strength", "0.5", "--alpha", "0", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["pass"] is True
    assert G.main([str(tmp_path / "plain"), "--strength", "0.5", "--alpha", "0", "--out", str(out)]) == 1


# ------------------------------------------------------------ the base

def test_the_base_follows_the_discounts_verdicts():
    for pick, any8, base in (("helps", "tied", "disc"), ("tied", "helps", "disc"), ("helps", "helps", "disc"),
                             ("helps", "hurts", "disc"), ("tied", "tied", "ctrl"), ("hurts", "tied", "ctrl"),
                             ("tied", "hurts", "ctrl"), (None, None, "ctrl"), ("helps", None, "ctrl")):
        assert CH.decide({"pick": pick, "any8": any8, "greedy": "tied"})[0] == base, (pick, any8)
    assert CH.BASES["ctrl"]["alpha"] == 0.0 and CH.BASES["disc"]["alpha"] == 0.5
    assert CH.BASES["ctrl"]["base_arm"] % 42 == "runs/qwen3.5-4b-opd27b-grpo-s42"
    assert CH.BASES["disc"]["base_arm"] % 7 == "runs/qwen3.5-4b-opd27b-grpo-disc-s7"
    assert CH.BASES["ctrl"]["arm"] % 42 == "runs/qwen3.5-4b-opd27b-grpo-pen-s42"
    assert CH.BASES["disc"]["arm"] % 42 == "runs/qwen3.5-4b-opd27b-grpo-discpen-s42"


def test_the_base_is_decided_once_and_an_unreadable_report_means_alone(tmp_path):
    out = tmp_path / "chosen.json"
    assert CH.main(["--out", str(out)], verdicts_fn=lambda: {"pick": "helps", "any8": "tied"}) == 0
    first = json.loads(out.read_text())
    assert (first["base"], first["alpha"], first["label"]) == ("disc", 0.5, "discpen")
    assert CH.main(["--out", str(out)], verdicts_fn=lambda: {"pick": "tied", "any8": "tied"}) == 0
    assert json.loads(out.read_text()) == first                          # a second call cannot change the arm

    def broken():
        raise RuntimeError("no such file")
    alone = tmp_path / "alone.json"
    assert CH.main(["--out", str(alone)], verdicts_fn=broken) == 0
    got = json.loads(alone.read_text())
    assert (got["base"], got["alpha"], got["label"]) == ("ctrl", 0.0, "pen") and "could not be read" in got["reason"]


# ------------------------------------------------------------ the driver

def function(name, src=DRIVER):
    return re.search(r"^%s\(\) \{.*?^\}$" % name, src, re.S | re.M).group(0)


def oneliner(name, src=DRIVER):
    return re.search(r"^%s\(\) \{.*\}$" % name, src, re.M).group(0)


def harness(tmp_path, *names, before=""):
    fns = "\n".join(function(n).replace("sleep 10", "sleep 0.01").replace('sleep "$WAIT_POLL"', "sleep 0.05")
                    for n in names)
    return "\n".join(["set -uo pipefail", "cd %s" % tmp_path, "CKPT=%s" % CKPT, "RUN=run", "PREV=prev", "mkdir -p run prev",
                      "STALL_MIN=30", "MAX_ATTEMPTS=3", "PAUSED_RC=3", "POLL=0.05", "WAIT_POLL=60", "SLOW_STEP_S=30",
                      "MODEL=m", "RHO=0.5", "COLLAPSE_DROP=8", "VAL=val.jsonl", "CONTROL_RUN=ctl", "VERIFIER=v",
                      "VERIFIER_INIT=vi", "SAMPLE_SEED=1", "SAMPLE_CALL=4", "PY=true",
                      "status() { echo \"$*\" >> status.txt; }", oneliner("paused"), oneliner("rows_in"),
                      "wait_idle() { :; }", "pct() { echo 50; }", before, fns])


def bash(script):
    subprocess.run(["bash", "-c", script], timeout=60, check=True)


def test_the_tested_driver_functions_are_the_discount_runs_unchanged():
    for name in ("has_checkpoint", "wait_idle", "watched", "sample_eval"):
        assert function(name) == function(name, DISCOUNT_DRIVER), name
    for name in ("has", "status", "paused", "card", "procs", "pct", "rows_in", "start_of"):
        assert oneliner(name) == oneliner(name, DISCOUNT_DRIVER), name
    for const in ("VERIFIER=", "VERIFIER_INIT=", "SAMPLE_SEED=", "SAMPLE_CALL=", "CONTROL_RUN=", "VAL=", "MODEL="):
        line = lambda src: next(l for l in src.splitlines() if l.startswith(const))  # noqa: E731
        assert line(DRIVER) == line(DISCOUNT_DRIVER), const                          # sampled and judged the same way


def test_the_driver_runs_the_preregistered_commands():
    assert "RHO=0.5" in DRIVER and "COLLAPSE_DROP=8" in DRIVER and 'STEPS:-"wait choose check s42 s7"' in DRIVER
    assert "PREV=runs/grpo_discount_2026-11-11" in DRIVER and "RUN=runs/grpo_penalty_2026-11-11" in DRIVER
    round_fn = function("grpo_round")
    assert 'scripts/grpo_penalty/train_grpo_penalty.py --model $MODEL --adapter "$adapter"' in round_fn
    assert ('--difficulty "$probe" --match-discount "$alpha" --wrong-penalty "$RHO" --collapse-drop "$COLLAPSE_DROP"'
            in round_fn)
    assert '--seed "$s"' in round_fn and "--wandb" in round_fn and "alpha=$(chosen alpha)" in round_fn
    for flag in ("--lr", "--num-generations", "--prompts-per-step", "--epochs", "--anchor-frac", "--cliff-frac",
                 "--pool", "--save-every", "--eval-every", "--scale-rewards", "--beta", "--logging-steps"):
        assert flag not in round_fn, flag                    # the trainer's defaults are the 2026-11-04 recipe
    arm = function("arm")
    assert '"$CONTROL_RUN/difficulty_probe_s$s.jsonl"' in arm
    assert 'sample_eval "$(chosen label)-s$s" "$(arm_of "$s")/final"' in arm
    assert oneliner("arm_of") == 'arm_of() { echo "runs/qwen3.5-4b-opd27b-grpo-$(chosen label)-s$1"; }'
    check = function("check_stage")
    assert '--match-discount "$alpha" --wrong-penalty "$RHO"' in check and "--max-steps 6" in check
    assert "--cliff-frac 0.3 --logging-steps 1" in check and "--collapse-drop" not in check
    assert 'touch "$out/STOP"' in check and '"${cmd[@]}" --resume' in check
    assert 'scripts/grpo_penalty/gate.py "$out" --strength "$RHO" --alpha "$alpha"' in check
    assert 'scripts/grpo_penalty/choose.py --out "$RUN/chosen.json"' in function("choose_stage")


def test_the_driver_never_uses_a_bare_wait_and_holds_one_lock():
    assert not [ln for ln in DRIVER.splitlines() if re.match(r"\s*wait\s*(#.*)?$", ln)]
    assert "flock -n 9" in DRIVER and "exit 7" in DRIVER and "trap 'touch \"$RUN/PAUSE\"" in DRIVER
    assert DRIVER.index("wait_prev; rc=$?") < DRIVER.index("choose_stage ||") < DRIVER.index("check_stage; rc=$?")
    launch, pause = (HERE / "launch.sh").read_text(encoding="utf-8"), (HERE / "pause.sh").read_text(encoding="utf-8")
    assert "bash scripts/grpo_discount/launch.sh" in launch and 'rm -f "$RUN/PAUSE"' in launch
    assert "bash scripts/grpo_discount/pause.sh" in pause and 'touch "$RUN/PAUSE"' in pause
    assert pause.index("if prev_running; then") < pause.index('touch "$RUN/PAUSE"')   # the discount run is paused first


def test_it_waits_for_the_discount_run_to_finish_not_merely_to_stop(tmp_path):
    before = "\n".join([oneliner("prev_running"), oneliner("prev_done")])
    script = harness(tmp_path, "wait_prev", before=before) + """
sleep 30 & echo $! > prev/driver.pid                      # the discount driver, alive
echo "t start: x" > prev/status.txt
( sleep 0.4; echo "t round s7: done" >> prev/status.txt; kill $(cat prev/driver.pid) ) &   # it dies without finishing
( sleep 1.2; echo "t done: check ref s42 s7" >> prev/status.txt ) &                        # later it does finish
wait_prev; echo $? > rc
date +%s.%N > finished
"""
    import time
    t0 = time.monotonic()
    bash(script)
    assert (tmp_path / "rc").read_text() == "0\n" and time.monotonic() - t0 > 1.1          # not at 0.4 s, when it only stopped
    status = (tmp_path / "status.txt").read_text()
    assert "wait: for the discount run" in status and status.strip().endswith("wait: the discount run has finished")
    assert not (tmp_path / "run" / "WAITING").exists()


def test_a_pause_ends_the_wait_and_a_finished_discount_run_is_not_waited_for(tmp_path):
    before = "\n".join([oneliner("prev_running"), oneliner("prev_done")])
    script = harness(tmp_path, "wait_prev", before=before) + """
echo "t start: x" > prev/status.txt
( sleep 0.3; touch run/PAUSE ) &
wait_prev; echo $? > paused_rc
rm run/PAUSE
echo "t done: check ref s42 s7" >> prev/status.txt
wait_prev; echo $? > done_rc
"""
    bash(script)
    assert (tmp_path / "paused_rc").read_text() == "3\n" and (tmp_path / "done_rc").read_text() == "0\n"
    assert not (tmp_path / "run" / "WAITING").exists()


def test_the_arm_and_its_flags_follow_the_chosen_base(tmp_path):
    for base, alpha, label in (("ctrl", 0.0, "pen"), ("disc", 0.5, "discpen")):
        d = tmp_path / base
        d.mkdir()
        (d / "run").mkdir()
        (d / "run" / "chosen.json").write_text(json.dumps({"base": base, "alpha": alpha, "label": label, "reason": "r"}))
        before = "\n".join(["PY=python3", oneliner("chosen"), oneliner("arm_of")])
        script = harness(d, "has_checkpoint", "grpo_round", before=before).replace('"PY=true",', "") + """
mkdir -p adapter; touch adapter/adapter_config.json; echo row > probe
watched() { echo "$*" >> calls.txt; return 1; }
grpo_round 42 adapter probe; echo $? > rc
"""
        bash(script.replace("PY=true\n", ""))
        calls = (d / "calls.txt").read_text().splitlines()
        assert len(calls) == 3 and (d / "rc").read_text() == "1\n"
        assert all("runs/qwen3.5-4b-opd27b-grpo-%s-s42/train.log" % label in c for c in calls)
        assert all("--match-discount %s --wrong-penalty 0.5 --collapse-drop 8" % alpha in c for c in calls)
        assert not any("--resume" in c for c in calls)


STUB_DRIVER = """#!/usr/bin/env bash
# stands in for run.sh: takes the lock, then idles until it is asked to pause
cd "$(dirname "$0")/../.."
RUN=runs/grpo_penalty_2026-11-11
mkdir -p "$RUN"
exec 9> "$RUN/driver.lock"
flock -n 9 || exit 7
echo $$ > "$RUN/driver.pid"
echo "t start" >> "$RUN/status.txt"
if [ -f stub_waiting ]; then touch "$RUN/WAITING"; fi
while [ ! -f "$RUN/PAUSE" ]; do sleep 0.1; done
echo "t paused" >> "$RUN/status.txt"
"""


def _chain_tree(tmp_path):
    """A stand-in repo: this folder's launch.sh and pause.sh as they are, a stub driver, and stubs for
    the discount run's two scripts that only record that they were called."""
    root = tmp_path / "repo"
    (root / "scripts" / "grpo_penalty").mkdir(parents=True)
    (root / "scripts" / "grpo_discount").mkdir(parents=True)
    (root / "runs" / "grpo_discount_2026-11-11").mkdir(parents=True)
    for f in ("launch.sh", "pause.sh"):
        (root / "scripts" / "grpo_penalty" / f).write_text((HERE / f).read_text(encoding="utf-8"))
        (root / "scripts" / "grpo_discount" / f).write_text(
            '#!/usr/bin/env bash\necho "discount %s" >> "$(dirname "$0")/../../calls.txt"\n' % f)
    (root / "scripts" / "grpo_penalty" / "run.sh").write_text(STUB_DRIVER)
    return root


def _sh(root, script):
    return subprocess.run(["bash", "scripts/grpo_penalty/" + script], cwd=root, timeout=90, capture_output=True,
                          text=True).stdout


def test_launch_resumes_a_stopped_discount_run_starts_the_driver_once_and_pause_stops_it(tmp_path):
    root = _chain_tree(tmp_path)
    run, prev = root / "runs" / "grpo_penalty_2026-11-11", root / "runs" / "grpo_discount_2026-11-11"
    (prev / "status.txt").write_text("t round s42: paused with a checkpoint\n")       # stopped before its end
    try:
        out = _sh(root, "launch.sh")
        assert "stopped before its end; resuming it" in out and "the penalty run: launched" in out
        assert (root / "calls.txt").read_text().split("\n")[0] == "discount launch.sh"
        again = _sh(root, "launch.sh")
        assert "the penalty run: going" in again and (run / "status.txt").read_text().count("t start") == 1
        out = _sh(root, "pause.sh")                                                   # the penalty driver holds "the card"
        assert "stopped after" in out and "The card is free." in out
        assert (run / "status.txt").read_text().strip().endswith("t paused") and (run / "PAUSE").exists()
        assert "discount pause.sh" not in (root / "calls.txt").read_text()            # the discount run was not running
        (prev / "status.txt").write_text("t done: check ref s42 s7\n")                # now it has finished
        out = _sh(root, "launch.sh")
        assert "the discount run: finished" in out and "pause request removed" in out
        assert (root / "calls.txt").read_text().count("discount launch.sh") == 2      # not called a third time
    finally:
        (run / "PAUSE").touch()


def test_pause_stops_the_discount_run_when_it_holds_the_card_and_leaves_the_waiting_driver_armed(tmp_path):
    root = _chain_tree(tmp_path)
    run, prev = root / "runs" / "grpo_penalty_2026-11-11", root / "runs" / "grpo_discount_2026-11-11"
    (root / "stub_waiting").touch()
    (prev / "status.txt").write_text("t round s42 attempt 1 (fresh)\n")
    sleeper = subprocess.Popen(["sleep", "60"])                                       # the discount driver, alive
    try:
        (prev / "driver.pid").write_text("%d\n" % sleeper.pid)
        out = _sh(root, "launch.sh")
        assert "the discount run: going" in out and "the penalty run: launched" in out
        assert not (root / "calls.txt").exists()                                      # a running run is not relaunched
        out = _sh(root, "pause.sh")
        assert "the discount run holds the card; pausing it" in out
        assert (root / "calls.txt").read_text() == "discount pause.sh\n"
        assert not (run / "PAUSE").exists()                                           # the waiting driver stays armed
        sleeper.kill()
        sleeper.wait()
        out = _sh(root, "pause.sh")                                                   # now nothing holds the card
        assert "nothing is using the card" in out and not (run / "PAUSE").exists()
        assert (run / "status.txt").read_text().count("t paused") == 0
    finally:
        sleeper.kill()
        (run / "PAUSE").touch()


def test_no_model_ids_thinking_or_home_paths_in_code():
    for f in CODE:
        text = (HERE / f).read_text(encoding="utf-8")
        assert "Qwen" + "/" not in text, f
        assert "enable_thinking" + "=True" not in text and "enable_thinking" + ": true" not in text, f
        assert "/home" + "/" not in text, f


# ------------------------------------------------------------ the report

@pytest.fixture(scope="module")
def report():
    return load("grpo_penalty_report_t", HERE / "report.py")


def test_meaning_by_verdict_and_base(report):
    assert report.meaning({"pick": None}, "ctrl") is None
    assert "on the plain reward" in report.meaning({"pick": "helps", "any8": "tied", "greedy": "tied"}, "ctrl")
    assert "on top of the discount" in report.meaning({"pick": "helps", "any8": "tied", "greedy": "tied"}, "disc")
    assert "the verifier is the limit" in report.meaning({"pick": "tied", "any8": "helps", "greedy": "tied"}, "ctrl")
    assert "no more RL rounds" in report.meaning({"pick": "tied", "any8": "tied", "greedy": "tied"}, "ctrl")
    stacked = report.meaning({"pick": "hurts", "any8": "tied", "greedy": "tied"}, "disc")
    assert "adds nothing to the discount" in stacked and "no more RL rounds" not in stacked
    assert "price" in report.meaning({"pick": "tied", "any8": "tied", "greedy": "hurts"}, "ctrl")


def test_train_hours_count_the_attempts_that_ended_in_a_pause(report, tmp_path):
    status = tmp_path / "status.txt"
    status.write_text("\n".join([
        't round s7: paused with a checkpoint: { "step": 387, "reason": "STOP file", '
        '"train_seconds_this_attempt": 7966, "peak_gpu_gb": 15.8}',
        't round s42: paused with a checkpoint: { "step": 10, "train_seconds_this_attempt": 100}',
        't round s7: paused with a checkpoint: { "step": 500, "train_seconds_this_attempt": 34}',
        "t round s7: done; full val 54.3%"]) + "\n")
    assert report.paused_seconds(7, status) == 8000 and report.paused_seconds(42, status) == 100
    assert report.paused_seconds(7, tmp_path / "missing.txt") == 0


def test_confident_wrong_is_the_rule_answering_wrongly(report):
    agree = {"a": {"asks": False, "top_right": False}, "b": {"asks": False, "top_right": True},
             "c": {"asks": True, "top_right": False}}
    assert report.confident_wrong(agree, ["a", "b", "c"]) == {"a": 1, "b": 0, "c": 0}


@local_only
def test_the_report_builds_on_what_exists(report):
    rep = report.build()
    assert rep["n_untouched"] == 295 and rep["n"] == 545
    ch = report.chosen()
    if ch is None:
        assert all(v is None for v in rep["verdict"].values()) and "No base is chosen yet" in rep["notes"][0]
    else:
        assert ch["base"] in ("ctrl", "disc")
    assert "# GRPO with the wrong-answer penalty" in report.render(rep)
