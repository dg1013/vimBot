"""CPU tests for scripts/grpo_sft_gated (gated GRPO straight from the SFT adapter): `pytest scripts/grpo_sft_gated`.

The driver's commands against the pre-registered recipe, its pause and resume paths on stubs, the fuel
gate's hand-off, and the report's readings on made-up rows: the sign of every reading, the verdicts,
and that they wait for both seeds. No model, no GPU, and no row of any dataset.
"""
import importlib.util
import json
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
LOCAL = (REPO / "data" / "splits" / "val.jsonl").exists() and (REPO / "runs" / "qwen3.5-4b-grpo-gated-leg2").exists()
local_only = pytest.mark.skipif(not LOCAL, reason="the splits and the served chain's runs are local-only")
DRIVER = (HERE / "run.sh").read_text(encoding="utf-8")
CODE = ("report.py", "run.sh", "launch.sh", "pause.sh", "test_grpo_sft_gated.py")
RECIPE_FLAGS = ("--lr", "--num-generations", "--prompts-per-step", "--epochs", "--max-steps", "--anchor-frac",
                "--cliff-frac", "--pool", "--refresh-every", "--save-every", "--eval-every", "--eval-subset",
                "--scale-rewards", "--beta", "--loss-type", "--temperature", "--warmup-steps", "--max-hours")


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
                      "PROBE=probe.jsonl", "VAL=val.jsonl", "TEST=test.jsonl",
                      "status() { echo \"$*\" >> status.txt; }", oneliner("paused"), oneliner("rows_in"),
                      "wait_idle() { :; }", "pct() { echo 50; }", before, fns])


def bash(script):
    subprocess.run(["bash", "-c", script], timeout=60, check=True)


# ------------------------------------------------------------ the driver

def test_the_driver_runs_the_preregistered_commands():
    assert 'STEPS:-"check ref probe s42 s7"' in DRIVER                    # the controls run only when asked
    assert "START=runs/qwen3.5-4b-sft/best" in DRIVER                     # the served chain's own start
    assert "GRPO1=runs/qwen3.5-4b-grpo/best" in DRIVER and "SERVED=runs/qwen3.5-4b-grpo-gated/best" in DRIVER
    round_fn = function("grpo_round")
    assert 'scripts/train_grpo_gated.py --model $MODEL --adapter "$START"' in round_fn
    assert '--seed "$s"' in round_fn and "--wandb" in round_fn and '"${gate[@]}" "${resume[@]}"' in round_fn
    command = re.search(r"scripts/train_grpo_gated\.py.*?\"\$\{resume\[@\]\}\"", round_fn, re.S).group(0)
    for flag in RECIPE_FLAGS:
        assert flag not in command, flag                     # the trainer's defaults are the served round's recipe
    assert 'grpo_round "$out" "$s" --difficulty "$PROBE"' in function("arm")
    assert 'grpo_round "$(ctrl_of "$1")" "$1" --no-gate' in function("control")
    probe = function("probe_stage")
    assert 'scripts/probe_difficulty.py --model $MODEL --adapter "$START"' in probe
    assert '--out "$PROBE" --seed "$PROBE_SEED" --stop-file "$stop"' in probe
    assert "--num-generations" not in probe and "--temperature" not in probe   # 8 samples at T 1, the defaults
    assert 'scripts/grpo_opd/fuel.py "$PROBE"' in probe and "FUEL_LOW_RC=5" in DRIVER
    ref = function("ref_stage")
    assert "sft) adapter=$START" in ref and "grpo1) adapter=$GRPO1" in ref and "served) adapter=$SERVED" in ref
    assert 'greedy_eval "$RUN/ref/$name" "$adapter" "$VAL" val' in ref
    ev = function("greedy_eval")
    assert 'scripts/baseline.py --model $MODEL --adapter "$adapter" --cases "$cases"' in ev and "--wandb" not in ev
    arm = function("arm")
    assert 'greedy_eval "$out" "$out/best" "$TEST" test' in arm and 'sample_eval "gated-s$s" "$out/best"' in arm
    se = function("sample_eval")
    assert '--cases "$VAL" --out "$samples" --seed "$SAMPLE_SEED" --prompts-per-call "$SAMPLE_CALL"' in se
    assert 'scripts/reranker/score.py --model $MODEL --init-adapter "$VERIFIER_INIT"' in se
    assert "VERIFIER=runs/reranker_2026-10-16/verifier-4b/best" in DRIVER and "SAMPLE_CALL=4" in DRIVER
    check = function("check_stage")
    assert '--adapter "$START"' in check and "--max-steps 2" in check and '--difficulty "$CHECK_PROBE"' in check


def test_the_folders_are_the_reports_folders():
    assert 'arm_of() { echo "runs/qwen3.5-4b-sft-gated-s$1"; }' in DRIVER
    assert 'ctrl_of() { echo "runs/qwen3.5-4b-sft-ungated-s$1"; }' in DRIVER
    assert "RUN=runs/grpo_sft_gated_2026-11-23" in DRIVER
    for name in ("launch.sh", "pause.sh"):
        text = (HERE / name).read_text(encoding="utf-8")
        assert "RUN=runs/grpo_sft_gated_2026-11-23" in text and "driver.lock" in text
    assert 'rm -f "$RUN/PAUSE"' in (HERE / "launch.sh").read_text(encoding="utf-8")
    assert 'touch "$RUN/PAUSE"' in (HERE / "pause.sh").read_text(encoding="utf-8")
    text = (HERE / "report.py").read_text(encoding="utf-8")
    assert '"runs/qwen3.5-4b-sft-gated-s%d"' in text and '"runs/qwen3.5-4b-sft-ungated-s%d"' in text
    assert 'REPO / "runs" / "grpo_sft_gated_2026-11-23"' in text and '"gated-s%d"' in text


def test_the_driver_never_uses_a_bare_wait_and_holds_one_lock():
    assert not [ln for ln in DRIVER.splitlines() if re.match(r"\s*wait\s*(#.*)?$", ln)]
    assert "flock -n 9" in DRIVER and "exit 7" in DRIVER
    assert '"$@" >> "$log" 2>&1 9>&- &' in DRIVER                       # a stage does not inherit the lock
    assert "trap 'touch \"$RUN/PAUSE\"" in DRIVER                        # a signal to the driver is a pause request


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


def test_a_paused_round_stops_and_a_failed_one_resumes_with_its_gate_flags(tmp_path):
    script = harness(tmp_path, "has_checkpoint", "grpo_round") + """
mkdir -p start arm/checkpoint-50; touch start/adapter_config.json
""" + sh_checkpoint("arm/checkpoint-50") + """
watched() { echo "$*" >> calls.txt; return ${NEXT_RC}; }
NEXT_RC=3 grpo_round arm 42 --difficulty probe.jsonl; echo $? > paused_rc
wc -l < calls.txt > paused_calls
rm calls.txt
NEXT_RC=1 grpo_round arm 7 --no-gate; echo $? > failed_rc
mv calls.txt resumed_calls.txt
touch arm/grpo_val.json
NEXT_RC=1 grpo_round arm 7 --no-gate; echo $? > done_rc
"""
    bash(script)
    assert (tmp_path / "paused_rc").read_text() == "3\n" and (tmp_path / "paused_calls").read_text().strip() == "1"
    assert "--difficulty probe.jsonl" in (tmp_path / "status.txt").read_text()
    resumed = (tmp_path / "resumed_calls.txt").read_text().splitlines()
    assert (tmp_path / "failed_rc").read_text() == "1\n" and len(resumed) == 3
    assert all("--resume" in c and "--no-gate" in c and "--seed 7" in c and "--adapter start" in c for c in resumed)
    assert (tmp_path / "done_rc").read_text() == "0\n"                   # a finished round is never rerun


def test_a_paused_greedy_eval_leaves_nothing_half_done_and_a_finished_one_is_kept(tmp_path):
    script = harness(tmp_path, "greedy_eval") + """
mkdir -p ad; touch ad/adapter_config.json
watched() { echo "$*" >> calls.txt; touch out/baseline_val.json; return ${NEXT_RC}; }
NEXT_RC=3 greedy_eval out ad val.jsonl val ref-x; echo $? > paused_rc
if [ -f out/baseline_val.json ]; then echo yes > kept; else echo no > kept; fi
NEXT_RC=0 greedy_eval out ad val.jsonl val ref-x; echo $? > done_rc
NEXT_RC=1 greedy_eval out ad val.jsonl val ref-x; echo $? > again_rc
wc -l < calls.txt > n_calls
"""
    bash(script)
    assert (tmp_path / "paused_rc").read_text() == "3\n" and (tmp_path / "kept").read_text() == "no\n"
    assert (tmp_path / "done_rc").read_text() == "0\n" and (tmp_path / "again_rc").read_text() == "0\n"
    assert (tmp_path / "n_calls").read_text().strip() == "2"            # the finished pass is not run again


def test_a_failed_greedy_eval_is_retried_and_then_reported(tmp_path):
    script = harness(tmp_path, "greedy_eval") + """
mkdir -p ad; touch ad/adapter_config.json
watched() { echo "$*" >> calls.txt; return 1; }
greedy_eval out ad val.jsonl val ref-x; echo $? > rc
"""
    bash(script)
    assert (tmp_path / "rc").read_text() == "1\n"
    assert len((tmp_path / "calls.txt").read_text().splitlines()) == 3


def test_no_round_runs_without_the_fuel_gates_go(tmp_path):
    script = harness(tmp_path, "arm", before="\n".join([
        oneliner("arm_of"), 'grpo_round() { echo "$*" >> calls.txt; return 0; }',
        'greedy_eval() { echo "eval $*" >> evals.txt; return 0; }', 'sample_eval() { echo "$*" >> samples.txt; return 0; }'])) + """
fuel_ok() { return 1; }
arm 42; echo $? > no_go_rc
fuel_ok() { return 0; }
arm 42; echo $? > go_rc
"""
    bash(script)
    assert (tmp_path / "no_go_rc").read_text() == "1\n" and (tmp_path / "go_rc").read_text() == "0\n"
    assert (tmp_path / "calls.txt").read_text().splitlines() == ["runs/qwen3.5-4b-sft-gated-s42 42 --difficulty probe.jsonl"]
    assert "runs/qwen3.5-4b-sft-gated-s42/best test.jsonl test" in (tmp_path / "evals.txt").read_text()
    assert (tmp_path / "samples.txt").read_text().split() == ["gated-s42", "runs/qwen3.5-4b-sft-gated-s42/best"]


def test_fuel_ok_reads_the_gates_file(tmp_path):
    script = "\n".join(["cd %s" % tmp_path, "RUN=run", "mkdir -p run", "PY=%s" % sys.executable, oneliner("fuel_ok"),
                        "fuel_ok; echo $? > missing",
                        "echo '{\"go\": false}' > run/fuel.json; fuel_ok; echo $? > low",
                        "echo '{\"go\": true}' > run/fuel.json; fuel_ok; echo $? > go"])
    bash(script)
    assert (tmp_path / "missing").read_text() != "0\n" and (tmp_path / "low").read_text() == "1\n"
    assert (tmp_path / "go").read_text() == "0\n"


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
    return load("grpo_sft_gated_report_t", HERE / "report.py")


def _rows(n_right, n=40):
    ids = ["r%02d" % i for i in range(n)]
    return ids, {"match": {i: int(k < n_right) for k, i in enumerate(ids)}}


def _readings(report, arm42, arm7, base):
    ids, _ = _rows(0)
    clean = ids[:30]
    rep = {"readings": {}, "pooled": {}, "verdict": {"S": None}}
    report.greedy_readings(rep, {42: arm42, 7: arm7}, {"S": {42: base, 7: base}}, ids, clean)
    return rep


def test_a_reading_is_the_arm_minus_its_comparator(report):
    _, low = _rows(0)
    _, high = _rows(20)
    up = _readings(report, high, high, low)
    assert up["pooled"]["S"]["untouched"]["diff_pts"] > 0 and up["verdict"]["S"] == "helps"
    assert up["readings"]["S"]["s42"]["untouched"]["gained"] == 20
    down = _readings(report, low, low, high)
    assert down["pooled"]["S"]["untouched"]["diff_pts"] < 0 and down["verdict"]["S"] == "hurts"
    split = _readings(report, high, low, low)                                 # one seed up, one level: tied
    assert split["verdict"]["S"] == "tied"


def test_the_verdicts_wait_for_both_seeds(report):
    _, low = _rows(0)
    _, high = _rows(20)
    rep = _readings(report, high, None, low)
    assert "s42" in rep["readings"]["S"] and "S" not in rep["pooled"] and rep["verdict"]["S"] is None
    ids, _ = _rows(0)
    rep = {"readings": {}, "pooled": {}, "verdict": {"E": None}}
    report.greedy_readings(rep, {42: high, 7: high}, {"E": None}, ids, ids[:30])   # no control ran: no reading
    assert rep["readings"] == {} and rep["verdict"]["E"] is None


def test_the_four_recipes_pool_val_and_test_and_read_arm_minus_base(report):
    val_ids, low = _rows(0)
    _, high = _rows(20)                                          # 20 of the first 30 val rows right
    test_ids = ["t%02d" % i for i in range(20)]
    t_low = {"match": {i: 0 for i in test_ids}}
    t_high = {"match": {i: int(k < 10) for k, i in enumerate(test_ids)}}   # 10 of 20 right

    def recipes(g42, t42, g7, t7):
        return report.four_recipes({"sft": low, "grpo1": high, "served": high, "gated": {42: g42, 7: g7}},
                                   {"sft": t_low, "grpo1": t_high, "served": t_high, "gated": {42: t42, 7: t7}},
                                   val_ids[:30], test_ids)
    fr = recipes(high, t_high, low, t_low)
    assert fr["n_both"] == 50
    assert fr["recipes"]["grpo1"]["both_pct"] == 60.0 and fr["recipes"]["sft"]["both_pct"] == 0.0   # 30 of 50
    assert fr["recipes"]["gated"]["both_pct"] == 30.0 and fr["recipes"]["gated"]["both_seeds"] == {"s42": 60.0, "s7": 0.0}
    pair = {(p["base"], p["arm"]): p for p in fr["pairs"]}
    assert len(pair) == 6 and pair[("sft", "grpo1")]["both"]["diff_pts"] == 60.0         # arm minus base
    assert pair[("served", "gated")]["both"]["diff_pts"] == -30.0 and pair[("served", "gated")]["verdict"] == "tied"
    fr = recipes(high, t_high, high, t_high)                    # both seeds ahead of SFT: helps
    pair = {(p["base"], p["arm"]): p for p in fr["pairs"]}
    assert pair[("sft", "gated")]["verdict"] == "helps" and pair[("served", "gated")]["verdict"] == "tied"
    assert len(report.four_recipes({}, {}, val_ids[:30], test_ids)["pairs"]) == 0       # nothing measured yet


def test_meaning_by_verdict(report):
    assert "candidate to replace" in report.meaning("S", "helps")
    assert "bought nothing measurable" in report.meaning("S", "tied") and "stays" in report.meaning("S", "tied")
    assert "chain stay" in report.meaning("S", "hurts")
    assert "cannot be credited to the gate" in report.meaning("E", "tied")
    assert report.meaning("E1", "tied") is None and report.meaning("S", None) is None


def test_the_mixed_share_is_what_is_left_of_all_right_and_none_right(report):
    w = {"reward_state/all_match_groups": [0.40, 0.55], "reward_state/no_match_groups": [0.15, 0.10]}
    assert report.mixed_share(w) == [0.45, 0.35]
    assert report.mixed_share({}) is None


@local_only
def test_the_comparison_is_the_served_chain_from_the_same_start():
    def cfg(folder):
        return json.loads((REPO / folder / "train_config.json").read_text(encoding="utf-8"))
    run1, served, leg2 = cfg("runs/qwen3.5-4b-grpo"), cfg("runs/qwen3.5-4b-grpo-gated"), cfg("runs/qwen3.5-4b-grpo-gated-leg2")
    assert run1["adapter_in"].endswith("runs/qwen3.5-4b-sft/best") and "gating" not in run1   # run 1: ungated, from SFT
    assert served["adapter_in"].endswith("runs/qwen3.5-4b-grpo/best") and served["gating"]["enabled"]
    assert leg2["adapter_in"].endswith("runs/qwen3.5-4b-grpo-gated/best")
    chosen = json.loads((REPO / "runs/qwen3.5-4b-grpo-gated-leg2/grpo_val.json").read_text(encoding="utf-8"))
    assert chosen["training"]["best_step"] == 0          # so leg 2's val rows are the served adapter's own


@local_only
def test_the_report_builds_on_partial_results(report, monkeypatch):
    monkeypatch.setattr(report.D, "agreement", lambda *a, **k: None)          # no sandbox runs in a unit test
    rep = report.build()
    assert rep["n"] == 545 and rep["n_untouched"] == 295
    both = all("gated from SFT, seed %d" % s in rep["arms"] for s in report.SEEDS)
    assert (rep["verdict"]["S"] in ("helps", "tied", "hurts")) if both else (rep["verdict"]["S"] is None)
    assert rep["arms"]["served 4B (recorded)"]["untouched_pct"] == 50.5   # the S comparator since 2026-11-04
    assert rep["chain"]["grpo1"]["best_step"] == 450 and rep["chain"]["served"]["best_step"] == 750
    assert "# Gated GRPO from the SFT adapter" in report.render(rep)
    # every paired step and test reading is the later adapter minus the earlier one (a paired difference on the
    # same rows is the difference of the two percentages, up to their rounding)
    step = {(r["base"], r["arm"]): r for r in rep["chain_steps"]}
    pct = {"sft": "SFT start (today's stack)", "grpo1": "GRPO run 1 (today's stack)", "served": "served 4B (recorded)"}
    for (base, arm), r in step.items():
        if "untouched" in r:
            want = rep["arms"][pct[arm]]["untouched_pct"] - rep["arms"][pct[base]]["untouched_pct"]
            assert abs(r["untouched"]["diff_pts"] - want) <= 0.15
    t = rep["test"]
    for s in report.SEEDS:
        for name in ("sft", "grpo1"):
            if ("s%d" % s) in t and (name + "_pct") in t:
                assert abs(t["s%d" % s]["vs_" + name]["diff_pts"] - (t["s%d" % s]["pct"] - t[name + "_pct"])) <= 0.15
    # the post hoc side by side: the same shares as the tables above, and every pair is the arm minus the base
    fr = rep["four_recipes"]
    assert fr["n_both"] == fr["n_untouched"] + fr["n_test"] == 295 + 429
    got = fr["recipes"]
    for name in ("sft", "grpo1"):
        if name in got:
            assert got[name]["untouched_pct"] == rep["arms"][pct[name]]["untouched_pct"]
            assert got[name]["test_pct"] == t[name + "_pct"]
    if "served" in got:
        assert got["served"]["untouched_pct"] == 50.5 and got["served"]["test_pct"] == t["served_pct"]
    for p in fr["pairs"]:
        assert abs(p["both"]["diff_pts"] - (got[p["arm"]]["both_pct"] - got[p["base"]]["both_pct"])) <= 0.15
        for s, r in p.get("seeds", {}).items():
            assert abs(r["diff_pts"] - (got["gated"]["both_seeds"][s] - got[p["base"]]["both_pct"])) <= 0.15
