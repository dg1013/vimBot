"""CPU tests for scripts/grpo_sft_gated_2ep (two gated epochs from the SFT adapter): `pytest scripts/grpo_sft_gated_2ep`.

The driver's commands against the pre-registered recipe; the copy of a round's resume state, checked byte for
byte; the check that gates every other stage; pause and resume on stubs; the report's wiring checks, readings
and epoch windows on made-up files; and the pace guard that keeps the 12 h stop for a resumed run. No model, no
GPU, and no row of any dataset.
"""
import datetime
import hashlib
import importlib.util
import json
import os
import pathlib
import re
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
LOCAL = ((REPO / "data" / "splits" / "val.jsonl").exists()
         and (REPO / "runs" / "qwen3.5-4b-sft-gated-s42" / "checkpoint-818").exists())
local_only = pytest.mark.skipif(not LOCAL, reason="the splits and the 2026-11-23 rounds are local-only")
DRIVER = (HERE / "run.sh").read_text(encoding="utf-8")
CODE = ("report.py", "run.sh", "launch.sh", "pause.sh", "pace_guard.py", "test_grpo_sft_gated_2ep.py")
RECIPE_FLAGS = ("--lr", "--num-generations", "--prompts-per-step", "--max-steps", "--anchor-frac", "--cliff-frac",
                "--pool", "--refresh-every", "--save-every", "--eval-every", "--eval-subset", "--scale-rewards",
                "--beta", "--loss-type", "--temperature", "--warmup-steps", "--max-hours")
STATE = ("eval_history.jsonl", "difficulty_log.jsonl", "gate_history.json", "train_config.json")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def function(name, src=DRIVER):
    """One multi-line function of run.sh, as text."""
    return re.search(r"^%s\(\) \{.*?^\}$" % name, src, re.S | re.M).group(0)


def oneliner(name, src=DRIVER):
    return re.search(r"^%s\(\) \{.*\}$" % name, src, re.M).group(0)


def harness(tmp_path, *names, before=""):
    """The named functions of run.sh, with the card, the clock and python stubbed."""
    fns = "\n".join(function(n) for n in names)
    return "\n".join(["set -uo pipefail", "cd %s" % tmp_path, "CKPT=%s" % CKPT, "RUN=run", "mkdir -p run", "STALL_MIN=30", "MAX_ATTEMPTS=3",
                      "PAUSED_RC=3", "POLL=0.05", "SLOW_STEP_S=30", "MODEL=m", "PY=true", "START=start",
                      "PROBE=probe.jsonl", "VAL=val.jsonl", "TEST=test.jsonl", "RESUME_STEP=818", "EPOCHS=2",
                      'STATE_FILES="%s"' % " ".join(STATE),
                      "status() { echo \"$*\" >> status.txt; }", oneliner("paused"), oneliner("rows_in"),
                      oneliner("sha"), oneliner("src_of"), oneliner("arm_of"),
                      "wait_idle() { :; }", "pct() { echo 50; }", before, fns])


def bash(script):
    subprocess.run(["bash", "-c", script], timeout=60, check=True)


ADAPTER_818 = safetensors(b"adapter-818")


def fake_round(root, seed, final=ADAPTER_818, best=b"adapter-best"):
    """A finished one-epoch round as the 2026-11-23 driver leaves it, with made-up bytes."""
    d = root / ("runs/qwen3.5-4b-sft-gated-s%d" % seed)
    for sub in ("checkpoint-818", "checkpoint-800", "final", "best"):
        (d / sub).mkdir(parents=True)
    (d / "checkpoint-818" / "trainer_state.json").write_text('{"global_step": 818}')
    (d / "checkpoint-818" / "adapter_model.safetensors").write_bytes(ADAPTER_818)
    (d / "checkpoint-818" / "adapter_config.json").write_text("{}")
    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
        (d / "checkpoint-818" / name).write_bytes(torch_archive())
    (d / "checkpoint-800" / "trainer_state.json").write_text('{"global_step": 800}')
    (d / "final" / "adapter_model.safetensors").write_bytes(final)
    (d / "best" / "adapter_model.safetensors").write_bytes(best)
    for f in STATE + ("grpo_val.json", "exec_val.jsonl", "baseline_test.json"):
        (d / f).write_text("{}\n")
    return d


# ------------------------------------------------------------ the driver

def test_the_driver_runs_the_preregistered_commands():
    assert 'STEPS:-"check stack x42 x7"' in DRIVER
    assert "START=runs/qwen3.5-4b-sft/best" in DRIVER and "SERVED=runs/qwen3.5-4b-grpo-gated/best" in DRIVER
    assert "PROBE=runs/grpo_sft_gated_2026-11-23/difficulty_probe_sft.jsonl" in DRIVER   # the rounds' own probe
    assert "RESUME_STEP=818" in DRIVER and "EPOCHS=2" in DRIVER                         # 1,636 steps: the chain's
    cont = function("continue_round")
    assert 'scripts/train_grpo_gated.py --model $MODEL --adapter "$START"' in cont
    assert '--seed "$s"' in cont and "--wandb" in cont
    assert '--difficulty "$PROBE" --epochs "$EPOCHS" --resume' in cont                   # always a resume
    command = re.search(r"scripts/train_grpo_gated\.py.*?--resume", cont, re.S).group(0)
    for flag in RECIPE_FLAGS:
        assert flag not in command, flag                    # the trainer's defaults are the rounds' own recipe
    assert 'seed_state "$s" "$out" || return 1' in cont
    check = function("check_stage")
    assert '--epochs "$EPOCHS" --max-steps $((RESUME_STEP + 2)) --eval-every 2 --eval-subset 8' in check
    assert '--difficulty "$PROBE"' in check and "--resume" in check and 'seed_state 42 "$out"' in check
    assert 'report.py --check "$out" --source "$(src_of 42)"' in check and "--end-step $((RESUME_STEP + 2))" in check
    assert 'greedy_eval "$RUN/stack/served" "$SERVED" "$VAL" val' in function("stack_stage")
    arm = function("arm")
    assert 'greedy_eval "$out" "$out/best" "$TEST" test' in arm and 'sample_eval "gated-2ep-s$s" "$out/best"' in arm
    se = function("sample_eval")
    assert '--cases "$VAL" --out "$samples" --seed "$SAMPLE_SEED" --prompts-per-call "$SAMPLE_CALL"' in se
    assert "SAMPLE_SEED=20261123" in DRIVER and "SAMPLE_CALL=4" in DRIVER   # the one-epoch arms' own
    assert "VERIFIER=runs/reranker_2026-10-16/verifier-4b/best" in DRIVER


def test_the_folders_are_the_reports_folders():
    assert 'src_of() { echo "runs/qwen3.5-4b-sft-gated-s$1"; }' in DRIVER
    assert 'arm_of() { echo "runs/qwen3.5-4b-sft-gated-2ep-s$1"; }' in DRIVER
    assert "RUN=runs/grpo_sft_gated_2ep_2026-11-24" in DRIVER
    for name in ("launch.sh", "pause.sh"):
        text = (HERE / name).read_text(encoding="utf-8")
        assert "RUN=runs/grpo_sft_gated_2ep_2026-11-24" in text and "driver.lock" in text
    assert 'rm -f "$RUN/PAUSE"' in (HERE / "launch.sh").read_text(encoding="utf-8")
    assert 'touch "$RUN/PAUSE"' in (HERE / "pause.sh").read_text(encoding="utf-8")
    text = (HERE / "report.py").read_text(encoding="utf-8")
    assert '"runs/qwen3.5-4b-sft-gated-2ep-s%d"' in text and 'REPO / "runs" / "grpo_sft_gated_2ep_2026-11-24"' in text
    assert '"gated-2ep-s%d"' in text and "RESUME_STEP = 818" in text
    assert " ".join(STATE) in DRIVER                         # the files the trainer's resume reads


def test_the_driver_never_uses_a_bare_wait_and_holds_one_lock():
    assert not [ln for ln in DRIVER.splitlines() if re.match(r"\s*wait\s*(#.*)?$", ln)]
    assert "flock -n 9" in DRIVER and "exit 7" in DRIVER
    assert '"$@" >> "$log" 2>&1 9>&- &' in DRIVER                       # a stage does not inherit the lock
    assert "trap 'touch \"$RUN/PAUSE\"" in DRIVER                        # a signal to the driver is a pause request
    assert 'status "stopping: the check did not pass"; exit 1' in DRIVER  # a failed check stops everything


def test_seed_state_copies_the_resume_state_and_checks_it_byte_for_byte(tmp_path):
    src = fake_round(tmp_path, 42)
    fake_round(tmp_path, 7, final=b"not the checkpoint")                 # a copy that cannot match
    (tmp_path / "kept").mkdir()
    (tmp_path / "kept" / "marker").write_text("x")
    script = harness(tmp_path, "seed_state") + """
seed_state 42 dst; echo $? > ok_rc
seed_state 7 dst7; echo $? > bad_rc
seed_state 42 kept; echo $? > kept_rc
"""
    bash(script)
    assert (tmp_path / "ok_rc").read_text() == "0\n"
    dst = tmp_path / "dst"
    assert sorted(p.name for p in dst.iterdir()) == sorted(STATE + ("best", "checkpoint-818", "seeded_from.json"))
    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):                    # the whole resume state
        assert (dst / "checkpoint-818" / name).read_bytes() == (src / "checkpoint-818" / name).read_bytes()
    rec = json.loads((dst / "seeded_from.json").read_text())
    assert rec["step"] == 818 and rec["source"] == "runs/qwen3.5-4b-sft-gated-s42"
    assert rec["checkpoint_sha256"] == hashlib.sha256(ADAPTER_818).hexdigest()
    assert rec["best_sha256"] == hashlib.sha256(b"adapter-best").hexdigest()
    assert (tmp_path / "bad_rc").read_text() == "1\n"
    assert not (tmp_path / "dst7").exists() and not (tmp_path / "dst7.copying").exists()
    assert "does not match" in (tmp_path / "status.txt").read_text()
    assert (tmp_path / "kept_rc").read_text() == "0\n"                   # an existing folder is never copied over
    assert [p.name for p in (tmp_path / "kept").iterdir()] == ["marker"]


def test_a_failed_wiring_check_fails_the_check_and_a_passed_one_is_kept(tmp_path):
    (tmp_path / "pystub").write_text("#!/usr/bin/env bash\nexit ${CHECK_RC:-0}\n")
    (tmp_path / "pystub").chmod(0o755)
    script = harness(tmp_path, "check_stage", before="\n".join([
        "PY=./pystub", 'seed_state() { mkdir -p "$2"; }', 'watched() { echo "$*" >> calls.txt; return 0; }',
        "mkdir -p start; touch start/adapter_config.json; head() { :; }"])) + """
export CHECK_RC=1; check_stage; echo $? > failed_rc
if [ -f run/check/check.ok ]; then echo yes > ok_after_fail; else echo no > ok_after_fail; fi
export CHECK_RC=0; check_stage; echo $? > passed_rc
export CHECK_RC=1; check_stage; echo $? > again_rc
wc -l < calls.txt > n_calls
"""
    bash(script)
    assert (tmp_path / "failed_rc").read_text() == "1\n" and (tmp_path / "ok_after_fail").read_text() == "no\n"
    assert (tmp_path / "passed_rc").read_text() == "0\n" and (tmp_path / "again_rc").read_text() == "0\n"
    assert (tmp_path / "n_calls").read_text().strip() == "2"            # a passed check is not run again
    assert "--max-steps 820" in (tmp_path / "calls.txt").read_text()


def test_a_paused_continuation_stops_and_a_failed_one_resumes(tmp_path):
    script = harness(tmp_path, "has_checkpoint", "continue_round", before='seed_state() { return 0; }') + """
mkdir -p start runs/qwen3.5-4b-sft-gated-2ep-s7/checkpoint-818; touch start/adapter_config.json
""" + sh_checkpoint("runs/qwen3.5-4b-sft-gated-2ep-s7/checkpoint-818") + """
watched() { echo "$*" >> calls.txt; return ${NEXT_RC}; }
NEXT_RC=3 continue_round 7; echo $? > paused_rc
wc -l < calls.txt > paused_calls
rm calls.txt
NEXT_RC=1 continue_round 7; echo $? > failed_rc
mv calls.txt resumed_calls.txt
touch runs/qwen3.5-4b-sft-gated-2ep-s7/grpo_val.json
NEXT_RC=1 continue_round 7; echo $? > done_rc
"""
    bash(script)
    assert (tmp_path / "paused_rc").read_text() == "3\n" and (tmp_path / "paused_calls").read_text().strip() == "1"
    resumed = (tmp_path / "resumed_calls.txt").read_text().splitlines()
    assert (tmp_path / "failed_rc").read_text() == "1\n" and len(resumed) == 3
    assert all("--epochs 2 --resume" in c and "--seed 7" in c and "--adapter start" in c
               and "--difficulty probe.jsonl" in c for c in resumed)
    assert (tmp_path / "done_rc").read_text() == "0\n"                   # a finished continuation is never rerun


def test_no_continuation_starts_without_its_copied_state(tmp_path):
    script = harness(tmp_path, "has_checkpoint", "continue_round", before='seed_state() { return 1; }') + """
mkdir -p start; touch start/adapter_config.json
watched() { echo "$*" >> calls.txt; return 0; }
continue_round 42; echo $? > rc
"""
    bash(script)
    assert (tmp_path / "rc").read_text() == "1\n" and not (tmp_path / "calls.txt").exists()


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


def test_no_model_ids_thinking_or_home_paths_in_code():
    for f in CODE:
        text = (HERE / f).read_text(encoding="utf-8")
        assert "Qwen" + "/" not in text, f
        assert "enable_thinking" + "=True" not in text and "enable_thinking" + ": true" not in text, f
        assert "/home" + "/" not in text, f


# ------------------------------------------------------------ the report

@pytest.fixture(scope="module")
def report():
    pytest.importorskip("torch")
    return load("grpo_sft_gated_2ep_report_t", HERE / "report.py")


def fake_continuation(tmp_path, rows=4, best="48.8", best_step="50", observations=3, end=1636):
    """A made-up source round and a folder continued from it, as the trainer and the driver leave them."""
    src, d = tmp_path / "src", tmp_path / "arm"
    for sub in ("final", "best"):
        (src / sub).mkdir(parents=True)
    (src / "final" / "adapter_model.safetensors").write_bytes(b"A")
    (src / "best" / "adapter_model.safetensors").write_bytes(b"B")
    (src / "eval_history.jsonl").write_text("".join(json.dumps({"step": s, "exec_match_pct": p}) + "\n" for s, p in
                                                    ((0, 40.0), (50, 48.8), (800, 48.8), (818, 47.6), (900, 50.0))))
    (src / "difficulty_log.jsonl").write_text('{"id": "a"}\n{"id": "b"}\n{"id": "a"}\n')
    (d / ("checkpoint-%d" % end)).mkdir(parents=True)
    (d / ("checkpoint-%d" % end) / "trainer_state.json").write_text(json.dumps({"global_step": end}))
    (d / "grpo_val.json").write_text("{}")
    (d / "seeded_from.json").write_text(json.dumps({"step": 818, "checkpoint_sha256": hashlib.sha256(b"A").hexdigest(),
                                                    "best_sha256": hashlib.sha256(b"B").hexdigest()}))
    (d / "train.log").write_text(
        "difficulty: 6548 observations from probe.jsonl\n"
        "difficulty: %d observations from this run's log arm/difficulty_log.jsonl\n"
        "resuming from checkpoint-818: %d evaluation rows kept, best so far %s%% at step %s\n" % (
            observations, rows, best, best_step))
    return src, d


def test_the_wiring_check_holds_on_a_good_continuation_and_names_each_fault(tmp_path, report):
    src, d = fake_continuation(tmp_path)
    assert report.check_continuation(d, src) == []             # 4 rows to 818, the first 48.8% (step 50), 3 groups
    for kwargs, words in (({"rows": 5}, "evaluation rows"), ({"best": "47.6"}, "best so far"),
                          ({"best_step": "800"}, "best so far"),       # a tie goes to the earlier step
                          ({"observations": 2}, "observations"), ({"end": 1600}, "newest checkpoint")):
        sub = tmp_path / ("case-%s" % "-".join("%s%s" % kv for kv in kwargs.items()))
        sub.mkdir()
        s, a = fake_continuation(sub, **kwargs)
        fails = report.check_continuation(a, s)
        assert any(words in f for f in fails), (kwargs, fails)
    (src / "best" / "adapter_model.safetensors").write_bytes(b"changed")
    assert any("best/" in f for f in report.check_continuation(d, src))
    assert any("820" in f for f in report.check_continuation(d, src, end_step=820))


def test_expected_resume_keeps_the_steps_up_to_the_resume_only(tmp_path, report):
    src, _ = fake_continuation(tmp_path)
    assert report.expected_resume(src) == {"rows": 4, "best": 48.8, "best_step": 50, "observations": 3}


def test_expected_resume_counts_only_the_log_rows_a_resume_keeps(tmp_path, report):
    src, _ = fake_continuation(tmp_path)
    with open(src / "difficulty_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write('{"id": "b", "step": 819}\n{"id": "c", "step": 818}\n')
    assert report.expected_resume(src)["observations"] == 4


def _views(n_right, n=40, test_right=None):
    ids = ["r%02d" % i for i in range(n)]
    v = {"match": {i: int(k < n_right) for k, i in enumerate(ids)}}
    t = None
    if test_right is not None:
        t = {"match": {"t%02d" % i: int(i < test_right) for i in range(20)}}
    return {"val": v, "test": t}


def _readings(report, arm42, arm7, base42, base7=None):
    ids = ["r%02d" % i for i in range(40)]
    clean, test_ids = ids[:30], ["t%02d" % i for i in range(20)]
    rows_of = report.set_ids(clean, ids, test_ids)
    view = lambda a: report.views(a, clean, ids, test_ids) if a is not None else None
    rep = {"readings": {}, "pooled": {}, "verdict": {"H": None}}
    report.greedy_readings(rep, {42: view(arm42), 7: view(arm7)},
                           {"H": {42: view(base42), 7: view(base7 if base7 is not None else base42)}}, rows_of)
    return rep


def test_a_reading_is_the_arm_minus_its_comparator_on_every_set(report):
    low, high = _views(0, test_right=0), _views(20, test_right=10)
    up = _readings(report, high, high, low)
    assert up["pooled"]["H"]["untouched"]["diff_pts"] > 0 and up["verdict"]["H"]["untouched"] == "helps"
    assert up["readings"]["H"]["s42"]["untouched"]["gained"] == 20
    assert up["readings"]["H"]["s42"]["both"]["n"] == 50 and up["readings"]["H"]["s42"]["test"]["n"] == 20
    assert up["pooled"]["H"]["both"]["diff_pts"] == 60.0                     # 30 of 50 against none
    down = _readings(report, low, low, high)
    assert down["verdict"]["H"]["untouched"] == "hurts" and down["verdict"]["H"]["both"] == "hurts"
    split = _readings(report, high, low, low)                               # one seed up, one level: tied
    assert split["verdict"]["H"]["untouched"] == "tied"
    own = _readings(report, high, high, high, low)        # each seed against its own base: level at 42, up at 7
    assert own["readings"]["H"]["s42"]["untouched"]["diff_pts"] == 0 and own["verdict"]["H"]["untouched"] == "tied"


def test_the_verdicts_wait_for_both_seeds_and_a_set_waits_for_its_rows(report):
    low, high = _views(0, test_right=0), _views(20, test_right=10)
    rep = _readings(report, high, None, low)
    assert "s42" in rep["readings"]["H"] and "H" not in rep["pooled"] and rep["verdict"]["H"] is None
    no_test = _readings(report, _views(20), _views(20), low)                # no test rows yet: no "both", no "test"
    assert set(no_test["pooled"]["H"]) == {"untouched", "all"} and set(no_test["verdict"]["H"]) == {"untouched", "all"}


def test_the_epoch_windows_split_at_the_resume(tmp_path, report):
    d = tmp_path / "arm" / "checkpoint-1636"
    d.mkdir(parents=True)
    rows = [{"step": s, "reward_state/all_match_groups": 0.2 if s <= 818 else 0.4,
             "reward_state/no_match_groups": 0.1, "reward_state/zero_signal_groups": 0.3 if s <= 818 else 0.5,
             "entropy": 0.25 if s <= 100 else 0.1} for s in range(5, 1637, 5)]
    (d / "trainer_state.json").write_text(json.dumps({"log_history": rows}))
    w = report.epoch_windows(tmp_path / "arm")
    assert set(w) == {"epoch 1, first 100", "epoch 1, last 100", "epoch 2, first 100", "epoch 2, last 100"}
    assert w["epoch 1, first 100"] == {"mixed": 0.7, "zero_signal": 0.3, "entropy": 0.25}
    assert w["epoch 2, last 100"] == {"mixed": 0.5, "zero_signal": 0.5, "entropy": 0.1}


def test_meaning_by_verdict(report):
    assert "candidate to replace" in report.meaning("S2", "helps")
    assert "either order" in report.meaning("S2", "tied") and "stays" in report.meaning("S2", "tied")
    assert "chain stay" in report.meaning("S2", "hurts")
    assert "nothing measurable" in report.meaning("H", "tied")
    assert report.meaning("E1p", "tied") is None and report.meaning("S2", None) is None


@local_only
def test_the_sources_are_finished_one_epoch_rounds_from_the_sft_adapter():
    for s, best in ((42, (48.8, 300)), (7, (49.2, 450))):
        d = REPO / ("runs/qwen3.5-4b-sft-gated-s%d" % s)
        cfg = json.loads((d / "train_config.json").read_text(encoding="utf-8"))
        assert cfg["adapter_in"].endswith("runs/qwen3.5-4b-sft/best") and cfg["gating"]["enabled"]
        assert cfg["optimization"]["epochs"] == 1.0 and cfg["optimization"]["max_steps"] == -1
        assert cfg["optimization"]["schedule"] == "constant_with_warmup"     # nothing depends on the budget
        st = json.loads((d / "checkpoint-818" / "trainer_state.json").read_text(encoding="utf-8"))
        assert st["global_step"] == st["max_steps"] == 818 and st["epoch"] == 1.0
        for f in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
            assert (d / "checkpoint-818" / f).exists(), f
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        assert sha(d / "checkpoint-818" / "adapter_model.safetensors") == sha(d / "final" / "adapter_model.safetensors")
        sel = json.loads((d / "best" / "selection.json").read_text(encoding="utf-8"))
        assert (sel["value"], sel["step"]) == best


@local_only
def test_the_report_builds_before_any_continuation_has_run(report, monkeypatch):
    monkeypatch.setattr(report.D, "agreement", lambda *a, **k: None)          # no sandbox runs in a unit test
    want = {42: {"rows": 18, "best": 48.8, "best_step": 300, "observations": 6544},
            7: {"rows": 18, "best": 49.2, "best_step": 450, "observations": 6544}}
    for s in report.SEEDS:
        assert report.expected_resume(report.one_epoch_folder(s)) == want[s]
    rep = report.build()
    assert rep["n"] == 545 and rep["n_untouched"] == 295 and rep["n_both"] == 724
    arms = rep["arms"]
    assert arms["served 4B (recorded)"]["untouched_pct"] == 50.5 and arms["served 4B (recorded)"]["test_pct"] == 54.3
    assert arms["SFT adapter (2026-11-23 ref)"]["untouched_pct"] == 42.4
    assert arms["GRPO run 1 (2026-11-23 ref)"]["untouched_pct"] == 48.1
    assert arms["one gated epoch, seed 42"]["untouched_pct"] == 47.1 and arms["one gated epoch, seed 7"]["untouched_pct"] == 44.4
    both = all(("two gated epochs, seed %d" % s) in arms for s in report.SEEDS)
    assert (rep["verdict"]["S2"] is not None) if both else (rep["verdict"]["S2"] is None)
    assert "# Two gated epochs from the SFT adapter" in report.render(rep)


# ------------------------------------------------------------ the pace guard (the 12 h stop for a resumed run)

@pytest.fixture(scope="module")
def guard():
    return load("grpo_sft_gated_2ep_pace_guard_t", HERE / "pace_guard.py")


def test_the_pace_guard_reads_the_newest_attempt_and_the_newest_resume(guard):
    status = "\n".join([
        "2026-11-24T22:10:10-05:00 x42: run/check seeded from src at step 818 (both adapters match byte for byte)",
        "2026-11-24T22:25:16-05:00 x42 attempt 1: --resume to step 1636 at seed 42, fed probe.jsonl",
        "2026-11-24T22:46:33-05:00 pace guard: x42 attempt 1: 14.2 s/step over 76 resumed steps",
    ])
    attempt, start = guard.attempt_running(status, 42)
    assert attempt == 1 and start.isoformat() == "2026-11-24T22:25:16-05:00"     # its own lines do not count
    assert guard.attempt_running(status, 7) is None
    for end in ("x42: done; full val 50.0%", "x42: paused with a checkpoint: {}", "x42 attempt 1 failed (rc 1)"):
        assert guard.attempt_running(status + "\n2026-11-25T02:00:00-05:00 " + end, 42) is None
    log = ("resuming from checkpoint-818: 18 evaluation rows kept\n 0/1636 [00:00<?, ?it/s] 819/1636 [ 900/1636 [\n"
           "resuming from checkpoint-900: 19 evaluation rows kept\n")
    assert guard.progress(log) is None                         # the new attempt has not stepped yet
    assert guard.progress(log + " 0/1636 [00:00<?, ?it/s] 905/1636 [01:10<") == (900, 905)
    assert guard.progress(" 5/1636 [00:10<") is None            # no resume yet


def test_the_projection_is_the_steps_left_at_this_attempts_pace_and_the_evaluations_left(guard):
    total, per_step, left = guard.projection(794, 818, 858, 1, 194)
    assert per_step == pytest.approx(15.0)                      # (794 - 194) s over 40 steps
    assert left == 16                                           # 900, 950, ..., 1600, and the last step's
    assert total == pytest.approx(794 + (1636 - 858) * 15.0 + 16 * 194 + 600)


def test_a_slow_continuation_gets_one_stop_and_a_normal_one_none(guard, tmp_path):
    arm = guard.arm_of(42, tmp_path)
    arm.mkdir(parents=True)
    (arm / "train.log").write_text("resuming from checkpoint-818: 18 evaluation rows kept\n 848/1636 [",
                                   encoding="utf-8")
    (arm / "eval_history.jsonl").write_text('{"step": 800, "eval_seconds": 190}\n', encoding="utf-8")
    start = "2026-11-24T22:00:00-05:00"
    status = start + " x42 attempt 1: --resume to step 1636\n"
    run = tmp_path / "run"
    run.mkdir()
    at = lambda minutes: datetime.datetime.fromisoformat(start) + datetime.timedelta(minutes=minutes)
    reported, stopped = set(), set()
    v = guard.look(42, status, at(7.5), root=tmp_path)          # 30 steps in 7.5 minutes: 15 s a step
    assert v["per_step"] == pytest.approx(15.0) and v["evals"] == 0 and not v["stop"] and 3 < v["hours"] < 5
    guard.act(v, run, reported, stopped, 12.0)
    assert not (arm / "STOP").exists()
    v = guard.look(42, status, at(30), root=tmp_path)           # the same 30 steps in 30 minutes: 60 s a step
    assert v["stop"] and v["hours"] > 12
    guard.act(v, run, reported, stopped, 12.0)
    assert (arm / "STOP").exists()
    assert guard.look(42, status, at(31), root=tmp_path) is None   # the stop is pending
    (arm / "STOP").unlink()                                     # the trainer took it
    guard.act(guard.look(42, status, at(32), root=tmp_path), run, reported, stopped, 12.0)
    assert not (arm / "STOP").exists()                          # once per attempt
    lines = (run / "status.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and "projected for this continuation" in lines[0] and "STOP written" in lines[1]
    assert guard.look(7, status, at(30), root=tmp_path) is None   # no attempt, nothing judged


def test_the_guard_knows_the_driver_by_its_pid_and_command_and_never_takes_its_lock(guard, tmp_path):
    assert not guard.driver_running(tmp_path)                   # no pid file
    (tmp_path / "driver.pid").write_text("%d\n" % os.getpid(), encoding="utf-8")
    assert not guard.driver_running(tmp_path)                   # alive, but not the driver
    # The stand-in keeps its own command line (`bash -c "sleep 30" <driver>` turns into `sleep 30` once bash runs it),
    # and says when it is up: until the child has exec'd, /proc shows the parent's command line, and a loaded machine
    # can hold a child in that window long enough for the guard to look.
    p = subprocess.Popen([sys.executable, "-c", "import time; print('up', flush=True); time.sleep(30)", guard.DRIVER],
                         stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "up"
        (tmp_path / "driver.pid").write_text("%d\n" % p.pid, encoding="utf-8")
        assert guard.driver_running(tmp_path)
    finally:
        p.kill()
        p.wait()
        p.stdout.close()
    assert not guard.driver_running(tmp_path)                   # it exited
    assert "driver.lock" not in (HERE / "pace_guard.py").read_text(encoding="utf-8")


def test_launch_starts_the_pace_guard_after_the_driver():
    text = (HERE / "launch.sh").read_text(encoding="utf-8")
    at = text.index("scripts/grpo_sft_gated_2ep/pace_guard.py")
    assert text.index("exec bash scripts/grpo_sft_gated_2ep/run.sh") < at
    assert "setsid nohup" in text[text.rindex("\n", 0, at - 1) - 120:at]
    assert '--max-hours "${PACE_MAX_HOURS:-12}"' in text and '"$RUN/pace_guard.log"' in text
