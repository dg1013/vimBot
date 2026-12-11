"""CPU tests for scripts/grpo_discount (the right-answer discount): `pytest scripts/grpo_discount`.

The discount by hand and its closed form; the trainer copy's drift guard, line for line and by
behaviour; the gate; the driver's commands, its pause and resume paths on stubs; the report's
readings on made-up files. No model, no GPU, and no row of any dataset.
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
for p in (REPO / "src", REPO / "scripts", HERE):
    sys.path.insert(0, str(p))
LOCAL = (REPO / "data" / "splits" / "val.jsonl").exists() and (REPO / "runs" / "grpo_opd_2026-11-04").exists()
local_only = pytest.mark.skipif(not LOCAL, reason="the splits and the control rounds are local-only")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D = load("grpo_discount_discount_t", HERE / "discount.py")
G = load("grpo_discount_gate_t", HERE / "gate.py")
DRIVER = (HERE / "run.sh").read_text(encoding="utf-8")
ORIGINAL = REPO / "scripts" / "train_grpo_gated.py"
COPY = HERE / "train_grpo_discount.py"
CODE = ("discount.py", "gate.py", "report.py", "run.sh", "launch.sh", "pause.sh", "train_grpo_discount.py",
        "test_grpo_discount.py")
EOS = 7


def _assistant(text):
    return [{"role": "assistant", "content": text}]


# ------------------------------------------------------------ the discount

def test_discount_by_hand():
    ids = ["a"] * 8 + ["b"] * 4 + ["c"] * 2
    states = (["match"] * 4 + ["valid_wrong"] * 2 + ["invalid", "parse"]      # a: 4 right of 8
              + ["match", "truncated", "invalid", "valid_wrong"]              # b: a lone right answer
              + ["valid_wrong", "invalid"])                                   # c: none right
    rewards = [1.2, 1.1, 1.0, 1.15, 0.1, 0.1, 0.0, 0.0, 1.19, 0.0, 0.0, 0.1, 0.1, 0.0]
    out = D.discount_rewards(ids, states, rewards, 0.5)
    assert out[:4] == pytest.approx([0.6, 0.55, 0.5, 0.575])                  # divided by sqrt(4)
    assert out[4:8] == [0.1, 0.1, 0.0, 0.0]                                   # the wrong answers keep their reward
    assert out[8] == 1.19                                                     # a lone right answer keeps all of it
    assert out[9:] == [0.0, 0.0, 0.1, 0.1, 0.0]
    assert D.discount_rewards(ids, states, rewards, 1.0)[:4] == pytest.approx([0.3, 0.275, 0.25, 0.2875])


def test_alpha_zero_changes_nothing_and_returns_a_new_list():
    rewards = [1.2, 0.1, 0.0]
    out = D.discount_rewards(["a"] * 3, ["match", "valid_wrong", "parse"], rewards, 0)
    assert out == rewards and out is not rewards


def test_a_match_always_outscores_a_wrong_answer_or_the_call_fails():
    for k in range(1, 9):                                                     # G = 8 at alpha 0.5: the run's setting
        states = ["match"] * k + ["valid_wrong"] * (8 - k)
        out = D.discount_rewards(["a"] * 8, states, [1.0] * k + [0.1] * (8 - k), 0.5)
        assert min(out[:k]) > 0.1 + 0.2                                       # 1 / sqrt(8) = 0.354
    with pytest.raises(ValueError, match="too steep"):
        D.discount_rewards(["a"] * 128, ["match"] * 128, [1.0] * 128, 0.5)    # 1 / sqrt(128) = 0.088
    with pytest.raises(ValueError):
        D.discount_rewards(["a"], ["match"], [1.0], -0.5)
    with pytest.raises(ValueError):
        D.discount_rewards(["a", "a"], ["match"], [1.0, 1.0], 0.5)


def test_the_group_mass_is_the_closed_form():
    from difficulty import fuel
    for g in (4, 8, 16):
        for k in range(g + 1):
            for alpha in (0.0, 0.5, 1.0):
                r = D.discount_rewards(["a"] * g, ["match"] * k + ["invalid"] * (g - k), [1.0] * k + [0.0] * (g - k),
                                       alpha, floor=0.0)      # the identity is about the gradient, not the floor
                mean = statistics.fmean(r)
                assert sum((x - mean) ** 2 for x in r) == pytest.approx(D.group_mass(k, g, alpha))
            assert D.group_mass(k, g, 0.0) == pytest.approx(fuel(k, g))             # undiscounted: the fuel
            assert D.group_mass(k, g, 0.5) == pytest.approx((g - k) / g if k else 0.0)
    assert [round(D.group_mass(k, 8, 0.5), 3) for k in (1, 4, 7)] == [0.875, 0.5, 0.125]
    assert [round(D.group_mass(k, 8, 0.0), 3) for k in (1, 4, 7)] == [0.875, 2.0, 0.875]


# ------------------------------------------------------------ the trainer copy

def _unmarked(text):
    out, inside = [], False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("# [discount] begin"):
            inside = True
            continue
        if s.startswith("# [discount] end"):
            inside = False
            continue
        if inside or "[discount]" in line:
            continue
        out.append(line)
    return out


def test_every_change_to_the_gated_trainer_is_marked():
    """With the marked lines taken out, the copy IS the gated trainer, in order, less three lines
    that had to change: where the repo is, the reward builder's signature, and its one call."""
    orig = ORIGINAL.read_text(encoding="utf-8").splitlines()
    replaced = ["REPO = pathlib.Path(__file__).resolve().parents[1]",
                "def make_reward(eos_id, len_cap, timeout, workers, book=None):",
                "                            book=book)"]
    for line in replaced:
        assert orig.count(line) == 1, line
    assert _unmarked(COPY.read_text(encoding="utf-8")) == [l for l in orig if l not in replaced]


def test_the_copy_declares_itself():
    src = COPY.read_text(encoding="utf-8")
    assert "This file is a copy of `scripts/train_grpo_gated.py`" in src
    assert src.count("[discount]") >= 12
    assert "Qwen" + "/" not in src and 'reg["hf_id"]' in src


@pytest.fixture(scope="module")
def trainers():
    import train_grpo_gated as gated
    return gated, load("train_grpo_discount_t", COPY)


def test_constants_cli_defaults_and_the_reward_table_are_the_gated_trainers(trainers):
    gated, T = trainers
    for name in ("REWARD_STATES", "REWARD_MATCH", "REWARD_VALID_WRONG", "BREVITY_BONUS", "TIMEOUT_RETRIES",
                 "CHECKPOINT_COMPLETE", "STOP_FILE", "PAUSED_MARKER", "PAUSED_RC"):
        assert getattr(T, name) == getattr(gated, name), name
    for state in gated.REWARD_STATES:
        for tokens in (0, 12, 96, 192):
            assert T.reward_for(state, tokens, 192) == gated.reward_for(state, tokens, 192)
    orig = {a.dest: a.default for a in gated.build_arg_parser()._actions}
    copy = {a.dest: a.default for a in T.build_arg_parser()._actions}
    assert set(copy) - set(orig) == {"match_discount"} and copy["match_discount"] == 0.0
    for dest, default in orig.items():
        assert copy[dest] == default, dest


def _batch():
    completions = ([_assistant("keys: dw")] * 3 + [_assistant("ex: %d")]             # a: 3 right of 4
                   + [_assistant("keys: dw"), _assistant("nope")])                   # b: 1 right of 2
    return dict(prompts=[None] * 6, completions=completions,
                completion_ids=[[1, 2, EOS], [1, 2, 3, 4, EOS], [1, 2, EOS], [1, 2, EOS], [1, 2, EOS], [1, EOS]],
                id=["a"] * 4 + ["b"] * 2, buffer_before=["x\n"] * 6, buffer_after=["y\n"] * 6, cursor=[[1, 1]] * 6)


def test_the_reward_with_no_discount_is_the_gated_trainers(trainers, monkeypatch):
    gated, T = trainers
    fake = lambda case, mode, command, timeout: "match" if mode == "keys" else "invalid"  # noqa: E731
    monkeypatch.setattr(gated, "execution_state", fake)
    monkeypatch.setattr(T, "execution_state", fake)
    want = gated.make_reward(EOS, 192, 5.0, 2)(**_batch())
    assert T.make_reward(EOS, 192, 5.0, 2)(**_batch()) == want
    assert T.make_reward(EOS, 192, 5.0, 2, match_discount=0.0)(**_batch()) == want


def test_the_reward_with_the_discount_divides_each_match_by_its_groups_matches(trainers, monkeypatch):
    gated, T = trainers
    from difficulty import DifficultyBook
    fake = lambda case, mode, command, timeout: "match" if mode == "keys" else "invalid"  # noqa: E731
    monkeypatch.setattr(gated, "execution_state", fake)
    monkeypatch.setattr(T, "execution_state", fake)
    plain = gated.make_reward(EOS, 192, 5.0, 2)(**_batch())
    book = DifficultyBook(["a", "b"], pool="latest")
    logged, extra = {}, {}
    got = T.make_reward(EOS, 192, 5.0, 2, book=book, match_discount=0.5)(
        **_batch(), log_metric=lambda k, v: logged.__setitem__(k, v), log_extra=lambda k, v: extra.__setitem__(k, v))
    assert got[:3] == pytest.approx([r / 3 ** 0.5 for r in plain[:3]])        # three matches share
    assert got[1] < got[0]                                                    # the brevity bonus survives inside it
    assert got[3] == 0.0 and got[4] == plain[4] and got[5] == 0.0             # a lone match keeps its reward
    assert logged["reward_state/undiscounted_reward"] == pytest.approx(statistics.fmean(plain))
    assert logged["reward_state/match"] == pytest.approx(4 / 6)               # the states are not discounted
    assert extra["state"] == ["match"] * 3 + ["invalid", "match", "parse"]
    assert book.pooled("a") == (3, 4, 1) and book.pooled("b") == (1, 2, 1)    # nor are the book's observations


def test_a_discount_that_lets_a_wrong_answer_catch_up_is_refused_at_startup():
    src = COPY.read_text(encoding="utf-8")
    assert "REWARD_MATCH / args.num_generations ** args.match_discount <= REWARD_VALID_WRONG" in src
    assert '"--match-discount must be 0 or more"' in src


# ------------------------------------------------------------ the gate

def _logged_batch(alpha, groups, discount=True, bend=None):
    """Rows as the trainer logs them: rewards by the reward table, discounted by the group's own k,
    and the advantage TRL computes from them under batch scaling."""
    rows = []
    for g, states in enumerate(groups):
        k = states.count("match")
        for n, state in enumerate(states):
            r = {"match": 1.2 - 0.001 * n, "valid_wrong": 0.1}.get(state, 0.0)
            if state == "match" and discount:
                r = r / k ** alpha
            rows.append({"step": 5, "prompt": "p%d" % g, "state": state, "executor_reward": r})
    sd = statistics.stdev(r["executor_reward"] for r in rows) + 1e-4
    for g in range(len(groups)):
        members = [r for r in rows if r["prompt"] == "p%d" % g]
        mean = statistics.fmean(r["executor_reward"] for r in members)
        for r in members:
            r["advantage"] = (r["executor_reward"] - mean) / sd
    if bend is not None:
        rows[0]["advantage"] += bend
    return rows


GROUPS = [["match", "match", "match", "invalid"], ["match", "valid_wrong", "parse", "truncated"],
          ["invalid"] * 4]


def test_gate_accepts_discounted_batches_and_refuses_plain_ones():
    problems, stats = G.check_batch(_logged_batch(0.5, GROUPS), 4, 0.5)
    assert problems == [] and stats["matches_seen_discounted"] == 3 and stats["advantages_reproduced"] == 12
    problems, stats = G.check_batch(_logged_batch(0.5, GROUPS, discount=False), 4, 0.5)
    assert len(problems) == 3 and "a match among 3 was paid" in problems[0] and stats["matches_seen_discounted"] == 0
    assert G.check_batch(_logged_batch(0.5, GROUPS, discount=False), 4, 0.0)[0] == []     # and reads plain rounds


def test_gate_refuses_an_advantage_the_reward_does_not_give_and_a_short_group():
    problems, _ = G.check_batch(_logged_batch(0.5, GROUPS, bend=0.05), 4, 0.5)
    assert len(problems) == 1 and "advantage" in problems[0]
    problems, _ = G.check_batch(_logged_batch(0.5, GROUPS)[:-1], 4, 0.5)
    assert any("not 4" in p for p in problems)


def _check_folder(tmp_path, alpha, groups, discount=True, summary=True):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    (tmp_path / "completions").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(_logged_batch(0.5, groups, discount=discount)),
                   str(tmp_path / "completions" / "completions_00005.parquet"))
    (tmp_path / "train_config.json").write_text(json.dumps({
        "grpo": {"num_generations": 4},
        "reward": {"match": 1.0, "valid_wrong": 0.1, "brevity_bonus": "0.2 * (1 - tokens / len_cap), match only",
                   "match_discount": {"alpha": alpha}}}))
    if summary:
        (tmp_path / "grpo_val.json").write_text("{}")
    return tmp_path


def test_gate_judges_a_folder(tmp_path):
    assert G.judge(_check_folder(tmp_path / "ok", 0.5, GROUPS), 0.5)["pass"]
    plain = G.judge(_check_folder(tmp_path / "plain", 0.5, GROUPS, discount=False), 0.5)
    assert not plain["pass"] and not plain["checks"]["rewards_and_advantages"]
    recipe = G.judge(_check_folder(tmp_path / "recipe", 0.0, GROUPS), 0.5)
    assert not recipe["pass"] and not recipe["checks"]["recipe"]
    idle = G.judge(_check_folder(tmp_path / "idle", 0.5, [["match", "invalid", "invalid", "invalid"]]), 0.5)
    assert not idle["pass"] and not idle["checks"]["discount_exercised"]       # configured but never exercised
    short = G.judge(_check_folder(tmp_path / "short", 0.5, GROUPS, summary=False), 0.5)
    assert not short["pass"] and not short["checks"]["full_path_ran"]
    assert not G.judge(tmp_path / "nothing", 0.5)["pass"]
    assert G.main([str(tmp_path / "ok"), "--alpha", "0.5", "--out", str(tmp_path / "gate.json")]) == 0
    assert json.loads((tmp_path / "gate.json").read_text())["pass"] is True
    assert G.main([str(tmp_path / "plain"), "--alpha", "0.5", "--out", str(tmp_path / "gate.json")]) == 1


# ------------------------------------------------------------ the driver

def function(name, src=DRIVER):
    """One multi-line function of run.sh, as text."""
    return re.search(r"^%s\(\) \{.*?^\}$" % name, src, re.S | re.M).group(0)


def oneliner(name, src=DRIVER):
    return re.search(r"^%s\(\) \{.*\}$" % name, src, re.M).group(0)


def harness(tmp_path, *names, before=""):
    """The named functions of run.sh, with the card, the clock and python stubbed."""
    fns = "\n".join(function(n).replace("sleep 10", "sleep 0.01") for n in names)
    return "\n".join(["set -uo pipefail", "cd %s" % tmp_path, "CKPT=%s" % CKPT, "RUN=run", "mkdir -p run", "STALL_MIN=30", "MAX_ATTEMPTS=3",
                      "PAUSED_RC=3", "POLL=0.05", "SLOW_STEP_S=30", "MODEL=m", "ALPHA=0.5", "VAL=val.jsonl",
                      "CONTROL_RUN=ctl", "VERIFIER=v", "VERIFIER_INIT=vi", "SAMPLE_SEED=1", "SAMPLE_CALL=4", "PY=true",
                      "FREE_MIB=4500", "FREE_UTIL=60", "MAX_WAIT=600",
                      "status() { echo \"$*\" >> status.txt; }", oneliner("paused"), oneliner("rows_in"),
                      "wait_idle() { :; }", "arm_of() { echo arm; }", "pct() { echo 50; }", before, fns])


def bash(script):
    subprocess.run(["bash", "-c", script], timeout=60, check=True)


def test_the_driver_runs_the_preregistered_commands():
    assert "ALPHA=0.5" in DRIVER and 'STEPS:-"check ref s42 s7"' in DRIVER
    round_fn = function("grpo_round")
    assert 'scripts/grpo_discount/train_grpo_discount.py --model $MODEL --adapter "$adapter"' in round_fn
    assert '--difficulty "$probe" --match-discount "$ALPHA"' in round_fn
    assert '--seed "$s"' in round_fn and "--wandb" in round_fn
    for flag in ("--lr", "--num-generations", "--prompts-per-step", "--epochs", "--anchor-frac", "--cliff-frac",
                 "--pool", "--save-every", "--eval-every", "--scale-rewards", "--beta"):
        assert flag not in round_fn, flag                    # the trainer's defaults are the 2026-11-04 recipe
    arm = function("arm")
    assert '"$CONTROL_RUN/difficulty_probe_s$s.jsonl"' in arm          # the control rounds' own probes
    assert 'sample_eval "disc-s$s" "$(arm_of "$s")/final"' in arm      # the final adapter, as for the controls
    ref = function("ref_stage")
    assert 'sample_eval "ctrl-s$s" "$(control_of "$s")/final"' in ref and 'sample_eval "start-s$s" "$(start_of "$s")"' in ref
    assert "CONTROL_RUN=runs/grpo_opd_2026-11-04" in DRIVER and "chosen.json" in DRIVER and "['adapter']" in DRIVER
    ev = function("sample_eval")
    assert 'scripts/probe_difficulty.py --model $MODEL --adapter "$adapter"' in ev
    assert '--cases "$VAL" --out "$samples" --seed "$SAMPLE_SEED" --prompts-per-call "$SAMPLE_CALL"' in ev
    assert '--stop-file "$stop"' in ev and "SAMPLE_CALL=4" in DRIVER           # 16 per call does not fit val's longest rows
    assert "--num-generations" not in ev and "--temperature" not in ev          # 8 samples at T 1: the probe's defaults
    assert 'scripts/reranker/score.py --model $MODEL --init-adapter "$VERIFIER_INIT"' in ev
    assert '--verifier "$VERIFIER" --examples "$examples" --cases "$VAL" --out "$scores"' in ev
    assert "VERIFIER=runs/reranker_2026-10-16/verifier-4b/best" in DRIVER
    check = function("check_stage")
    assert '--match-discount "$ALPHA"' in check and "--max-steps 6" in check
    assert 'touch "$out/STOP"' in check and '"${cmd[@]}" --resume' in check    # paused once, then resumed
    assert 'scripts/grpo_discount/gate.py "$out" --alpha "$ALPHA"' in check


def test_the_driver_never_uses_a_bare_wait_and_holds_one_lock():
    assert not [ln for ln in DRIVER.splitlines() if re.match(r"\s*wait\s*(#.*)?$", ln)]
    assert "flock -n 9" in DRIVER and "exit 7" in DRIVER
    assert '"$@" >> "$log" 2>&1 9>&- &' in DRIVER                       # a stage does not inherit the lock
    assert "trap 'touch \"$RUN/PAUSE\"" in DRIVER                        # a signal to the driver is a pause request
    for name in ("launch.sh", "pause.sh"):
        text = (HERE / name).read_text(encoding="utf-8")
        assert "driver.lock" in text and "runs/grpo_discount_2026-11-11" in text
    assert 'rm -f "$RUN/PAUSE"' in (HERE / "launch.sh").read_text(encoding="utf-8")
    assert 'touch "$RUN/PAUSE"' in (HERE / "pause.sh").read_text(encoding="utf-8")


def test_pause_reaches_the_stop_file_and_the_stage_ends_with_its_rc(tmp_path):
    fake = "while [ ! -f stop ]; do sleep 0.02; done; exit 3"
    bash(harness(tmp_path, "watched") + "\ntouch run/PAUSE\nwatched log.txt stop bash -c '%s'\necho $? > rc\n" % fake)
    assert (tmp_path / "rc").read_text() == "3\n"


def test_pause_stops_a_stage_that_has_no_stop_file(tmp_path):
    script = harness(tmp_path, "watched") + """
watched log.txt kill bash -c 'sleep 0.3; echo finished' ; echo $? > done_rc
touch run/PAUSE
watched log2.txt kill sleep 30; echo $? > paused_rc
"""
    bash(script)
    assert (tmp_path / "done_rc").read_text() == "0\n" and (tmp_path / "paused_rc").read_text() == "3\n"
    assert "this stage runs again on resume" in (tmp_path / "status.txt").read_text()


def test_the_pace_is_reported_once_per_attempt_and_a_slow_one_is_flagged(tmp_path):
    line = "[guard] %s s/step over 818 steps + 16 evals -> %s h projected"
    script = harness(tmp_path, "watched") + """
echo '%s' > log.txt
watched log.txt stop bash -c "echo '%s'; sleep 0.3"
""" % (line % ("16.0", "4.5"), line % ("45.5", "11.9"))
    bash(script)
    status = (tmp_path / "status.txt").read_text()
    assert status.count("pace:") == 1 and "45.5 s/step" in status and "16.0" not in status   # not the old attempt's
    assert "WARNING: slower than 30 s per step" in status
    (tmp_path / "b").mkdir()
    bash(harness(tmp_path / "b", "watched") + "\nwatched log.txt stop bash -c \"echo '%s'; sleep 0.3\"\n"
         % (line % ("16.7", "4.7")))
    assert "WARNING" not in (tmp_path / "b" / "status.txt").read_text()


def test_waiting_for_the_card_ends_on_a_pause(tmp_path):
    script = harness(tmp_path, "wait_idle", before="card() { echo '3,900'; }\nprocs() { echo 0; }").replace(
        "wait_idle() { :; }\n", "") + """
wait_idle; echo $? > free_rc
touch run/PAUSE
wait_idle; echo $? > paused_rc
"""
    bash(script)
    assert (tmp_path / "free_rc").read_text() == "0\n" and (tmp_path / "paused_rc").read_text() == "3\n"


def test_a_paused_round_stops_a_failed_one_resumes_and_a_half_written_checkpoint_does_not_count(tmp_path):
    script = harness(tmp_path, "has_checkpoint", "grpo_round") + """
mkdir -p adapter arm/checkpoint-50; touch adapter/adapter_config.json; echo row > probe
""" + sh_checkpoint("arm/checkpoint-50") + """
watched() { echo "$*" >> calls.txt; return ${NEXT_RC}; }
NEXT_RC=3 grpo_round 42 adapter probe; echo $? > paused_rc
wc -l < calls.txt > paused_calls
rm calls.txt
NEXT_RC=1 grpo_round 42 adapter probe; echo $? > failed_rc
mv calls.txt resumed_calls.txt
rm arm/checkpoint-50/trainer_state.json
NEXT_RC=1 grpo_round 42 adapter probe
touch arm/grpo_val.json
NEXT_RC=1 grpo_round 42 adapter probe; echo $? > done_rc
"""
    bash(script)
    assert (tmp_path / "paused_rc").read_text() == "3\n" and (tmp_path / "paused_calls").read_text().strip() == "1"
    resumed = (tmp_path / "resumed_calls.txt").read_text().splitlines()
    assert (tmp_path / "failed_rc").read_text() == "1\n" and len(resumed) == 3 and all("--resume" in c for c in resumed)
    assert all("--match-discount 0.5" in c and "arm/STOP" in c for c in resumed)
    fresh = (tmp_path / "calls.txt").read_text().splitlines()
    assert len(fresh) == 3 and not any("--resume" in c for c in fresh)        # trainer_state.json is written last
    assert (tmp_path / "done_rc").read_text() == "0\n"


FAKE_PY = r"""#!/usr/bin/env bash
# stands in for python: the three scripts sample_eval calls, reduced to their files
script=$1; shift
out=""; examples=""; cases=""
while [ $# -gt 0 ]; do
  case "$1" in --out) out=$2; shift ;; --examples) examples=$2; shift ;; --cases) cases=$2; shift ;; esac
  shift
done
echo "$script" >> calls.txt
case "$script" in
  scripts/probe_difficulty.py)
    have=$( [ -f "$out" ] && wc -l < "$out" || echo 0 )
    if [ -f FAIL_SAMPLING_AFTER ] && [ "$have" -eq 0 ]; then echo row >> "$out"; rm FAIL_SAMPLING_AFTER; exit 1; fi
    while [ "$( [ -f "$out" ] && wc -l < "$out" || echo 0 )" -lt "$(wc -l < "$cases")" ]; do echo row >> "$out"; done ;;
  scripts/reranker/build_examples.py) printf 'e1\ne2\ne3\ne4\ne5\n' > "$out" ;;
  scripts/reranker/score.py)
    if [ -f HANG_SCORING ]; then sleep 30; fi
    cp "$examples" "$out" ;;
esac
"""


def _eval_harness(tmp_path):
    (tmp_path / "fake_py.sh").write_text(FAKE_PY)
    (tmp_path / "val.jsonl").write_text("a\nb\nc\n")
    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter" / "adapter_config.json").write_text("{}")
    return harness(tmp_path, "watched", "sample_eval").replace("PY=true", "PY='bash fake_py.sh'")


def test_sampling_then_scoring_and_a_second_call_does_nothing(tmp_path):
    bash(_eval_harness(tmp_path) + "\nsample_eval ctrl adapter; echo $? > rc\ncp calls.txt first.txt\n"
         "sample_eval ctrl adapter; echo $? > rc2\n")
    assert (tmp_path / "rc").read_text() == "0\n" and (tmp_path / "rc2").read_text() == "0\n"
    assert (tmp_path / "first.txt").read_text().split() == [
        "scripts/probe_difficulty.py", "scripts/reranker/build_examples.py", "scripts/reranker/score.py"]
    assert (tmp_path / "calls.txt").read_text() == (tmp_path / "first.txt").read_text()        # nothing ran twice
    assert len((tmp_path / "run" / "samples" / "ctrl.jsonl").read_text().splitlines()) == 3
    assert len((tmp_path / "run" / "scores" / "ctrl.jsonl").read_text().splitlines()) == 5
    assert "eval ctrl: done (3 rows sampled, 5 candidates scored)" in (tmp_path / "status.txt").read_text()


def test_interrupted_sampling_continues_from_its_rows(tmp_path):
    bash(_eval_harness(tmp_path) + "\ntouch FAIL_SAMPLING_AFTER\nsample_eval ctrl adapter; echo $? > rc\n")
    assert (tmp_path / "rc").read_text() == "0\n"
    assert (tmp_path / "calls.txt").read_text().split().count("scripts/probe_difficulty.py") == 2
    assert "attempt 2 (1 of 3 rows so far)" in (tmp_path / "status.txt").read_text()
    assert len((tmp_path / "run" / "samples" / "ctrl.jsonl").read_text().splitlines()) == 3   # appended, not restarted


def test_a_pause_during_scoring_leaves_no_scores_and_the_resume_scores_again(tmp_path):
    script = _eval_harness(tmp_path) + """
touch HANG_SCORING
( sleep 0.6; touch run/PAUSE ) &
sample_eval ctrl adapter; echo $? > paused_rc
ls run/scores > scores_after_pause.txt
rm run/PAUSE HANG_SCORING
sample_eval ctrl adapter; echo $? > resumed_rc
"""
    bash(script)
    assert (tmp_path / "paused_rc").read_text() == "3\n"
    assert "ctrl.jsonl" not in (tmp_path / "scores_after_pause.txt").read_text().split()
    assert (tmp_path / "resumed_rc").read_text() == "0\n"
    calls = (tmp_path / "calls.txt").read_text().split()
    assert calls.count("scripts/probe_difficulty.py") == 1 and calls.count("scripts/reranker/score.py") == 2
    assert len((tmp_path / "run" / "scores" / "ctrl.jsonl").read_text().splitlines()) == 5


def test_no_model_ids_thinking_or_home_paths_in_code():
    for f in CODE:
        text = (HERE / f).read_text(encoding="utf-8")
        assert "Qwen" + "/" not in text, f
        assert "enable_thinking" + "=True" not in text and "enable_thinking" + ": true" not in text, f
        assert "/home" + "/" not in text, f


# ------------------------------------------------------------ the report

@pytest.fixture(scope="module")
def report():
    return load("grpo_discount_report_t", HERE / "report.py")


def test_meaning_by_verdict(report):
    assert report.meaning({"pick": None, "any8": None, "greedy": None}) is None
    assert "a separate decision" in report.meaning({"pick": "helps", "any8": "helps", "greedy": "tied"})
    assert "the verifier is the limit" in report.meaning({"pick": "tied", "any8": "helps", "greedy": "tied"})
    for pick in ("tied", "hurts"):
        for any8 in ("tied", "hurts"):
            assert "no more RL rounds" in report.meaning({"pick": pick, "any8": any8, "greedy": "tied"})
    assert "price" in report.meaning({"pick": "helps", "any8": "helps", "greedy": "hurts"})
    assert "price" not in report.meaning({"pick": "helps", "any8": "helps", "greedy": "helps"})


def _case():
    return {"id": "r1", "buffer_before": "one two\n", "buffer_after": "two\n", "cursor": [1, 1]}


def _entry(buffer, valid=True):
    return {"valid": valid, "timeout": False, "buffer_after": buffer}


def test_view_reads_the_samples_as_the_deployed_rule_does(report):
    rule = load("readings_sample_rule_t", REPO / "scripts" / "readings" / "sample_rule.py")
    case = _case()
    cmds = lambda ns: {"commands": [{"mode": "keys", "command": "c%d" % i, "n": n} for i, n in enumerate(ns)]}  # noqa: E731
    # 6 of 8 samples give the wanted buffer through two different commands, 2 give another
    row, entries = cmds([4, 2, 2]), [_entry("two\n"), _entry("two\n"), _entry("one\n")]
    v = report.view(case, row, entries)
    assert v == {"top_share": 0.75, "top_right": True, "asks": False}
    assert v["top_share"] == rule.sample_view(case, row, entries)["top_share"]
    # 5 of 8 on one result: the rule asks
    row, entries = cmds([5, 3]), [_entry("one\n"), _entry("two\n")]
    v = report.view(case, row, entries)
    assert v["asks"] and not v["top_right"] and v["top_share"] == rule.sample_view(case, row, entries)["top_share"]
    # 6 of 8 agree on a wrong result: it answers, wrongly
    v = report.view(case, cmds([6, 2]), [_entry("one\n"), _entry("two\n")])
    assert v == {"top_share": 0.75, "top_right": False, "asks": False}
    # a no-op and a vim error are not results
    row, entries = cmds([4, 3, 1]), [_entry("one two\n"), _entry("x\n", valid=False), _entry("two\n")]
    v = report.view(case, row, entries)
    assert v["asks"] and v["top_share"] == rule.sample_view(case, row, entries)["top_share"] == 0.125
    assert report.view(case, cmds([8]), [None]) == {"top_share": 0.0, "top_right": False, "asks": True}


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_sampled_reads_the_pick_and_any_of_8_and_waits_for_complete_files(report, tmp_path):
    ids = ["r1", "r2", "r3"]
    probe = [{"id": "r1", "k": 2, "G": 8, "commands": [{"mode": "ex", "command": "a", "state": "match", "n": 2},
                                                       {"mode": "ex", "command": "b", "state": "valid_wrong", "n": 6}]},
             {"id": "r2", "k": 3, "G": 8, "commands": [{"mode": "ex", "command": "a", "state": "match", "n": 3},
                                                       {"mode": "ex", "command": "b", "state": "invalid", "n": 5}]},
             {"id": "r3", "k": 0, "G": 8, "commands": []}]                    # nothing that parses: no answer
    examples = [{"id": i, "cand_mode": "ex", "cand_command": c, "label": l, "n": n, "greedy": False}
                for i, c, l, n in (("r1", "a", 1, 2), ("r1", "b", 0, 6), ("r2", "a", 1, 3), ("r2", "b", 0, 5))]
    scores = [{"id": i, "cand_mode": "ex", "cand_command": c, "score": s}
              for i, c, s in (("r1", "a", 2.0), ("r1", "b", -1.0), ("r2", "a", -3.0), ("r2", "b", 0.5))]
    paths = report.sample_paths("x", run=tmp_path)
    _write(paths["samples"], probe)
    _write(paths["examples"], examples)
    assert report.sampled(paths, ids) is None                                 # no scores yet
    _write(paths["scores"], scores[:-1])
    assert report.sampled(paths, ids) is None                                 # a candidate without a score
    _write(paths["scores"], scores)
    arm = report.sampled(paths, ids)
    assert arm["pick"] == {"r1": 1, "r2": 0, "r3": 0}                         # r2: the verifier prefers the wrong one
    assert arm["any8"] == {"r1": 1, "r2": 1, "r3": 0} and arm["k_mismatch"] == 0
    assert arm["share"] == {"r1": 0.25, "r2": 0.375, "r3": 0.0}
    assert report.sampled(paths, ids + ["r4"]) is None                        # a row not sampled yet


@local_only
def test_the_verdicts_wait_for_both_seeds(report):
    rep = report.build()
    assert rep["n_untouched"] == 295 and rep["n"] == 545
    both = all("disc-s%d" % s in rep["arms"] and "ctrl-s%d" % s in rep["arms"] for s in report.SEEDS)
    for reading, _ in report.READINGS[:2]:
        assert (rep["verdict"][reading] in ("helps", "tied", "hurts")) if both else (rep["verdict"][reading] is None)
    assert "# GRPO with the right-answer discount" in report.render(rep)
    assert rep["rounds"]["s42"]["ctrl"]["step0_rows"] == 126 and rep["rounds"]["s7"]["ctrl"]["step0_rows"] == 130
