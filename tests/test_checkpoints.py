"""Which checkpoint a run may resume from: the one test the trainers share
(`scripts/checkpoints.py`), and what a fresh start does with an earlier run's leftovers.
The drivers' use of the same test is pinned in `test_driver_checkpoints.py`."""
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import checkpoints  # noqa: E402

GRPO_TRAINERS = ("scripts/train_grpo.py", "scripts/train_grpo_gated.py", "scripts/ask_grpo/train_grpo_ask.py",
                 "scripts/grpo_discount/train_grpo_discount.py", "scripts/grpo_penalty/train_grpo_penalty.py")


def safetensors(payload=b"\0\0\0\0"):
    head = json.dumps({"w": {"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]}}).encode()
    return len(head).to_bytes(8, "little") + head + payload


def archive():
    """A whole zip archive laid out the way torch.save writes one (made-up contents)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("archive/data.pkl", b"made-up")
        z.writestr("archive/version", b"3")
    return buf.getvalue()


def checkpoint(root, step, adapter=None, skip=()):
    d = root / ("checkpoint-%d" % step)
    d.mkdir(parents=True)
    files = {"trainer_state.json": b'{"global_step": %d}' % step,
             "adapter_model.safetensors": safetensors() if adapter is None else adapter,
             "adapter_config.json": b"{}"}
    files.update({name: archive() for name in checkpoints.TRAINING_STATE})
    for name, data in files.items():
        if name not in skip:
            (d / name).write_bytes(data)
    return d


def test_a_checkpoint_with_a_cut_off_adapter_is_not_resumed_from(tmp_path, capsys):
    """The state file is written last, so it can be whole beside an adapter that is not:
    a full disk, or a copy that was interrupted. The old test looked at the file's name."""
    checkpoint(tmp_path, 50)
    checkpoint(tmp_path, 100, adapter=b"")
    whole = safetensors(b"x" * 64)
    checkpoint(tmp_path, 150, adapter=whole[:-10])
    checkpoint(tmp_path, 200, adapter=b"not a safetensors file at all")
    assert checkpoints.latest_checkpoint(tmp_path).name == "checkpoint-50"
    said = capsys.readouterr().out
    assert said.count("ignoring incomplete") == 3 and "cut off: " in said and "inside its header" in said
    assert checkpoints.checkpoint_problem(tmp_path / "checkpoint-50") is None
    assert "cut off" in checkpoints.checkpoint_problem(tmp_path / "checkpoint-150")


def test_a_newer_checkpoint_without_its_training_state_loses_to_an_older_complete_one(tmp_path, capsys):
    """Given only the adapter and trainer_state.json, transformers resumed at the recorded
    step with a fresh optimizer, a schedule started over and new random numbers, and the
    old test called that checkpoint complete."""
    checkpoint(tmp_path, 50)
    checkpoint(tmp_path, 100, skip=("optimizer.pt", "scheduler.pt", "rng_state.pth"))
    checkpoint(tmp_path, 150, skip=("rng_state.pth",))
    checkpoint(tmp_path, 200, skip=("adapter_config.json",))
    assert checkpoints.latest_checkpoint(tmp_path).name == "checkpoint-50"
    said = capsys.readouterr().out
    assert "missing optimizer.pt, scheduler.pt, rng_state.pth" in said and "missing rng_state.pth" in said
    assert "missing adapter_config.json" in said


def test_a_training_state_cut_short_or_not_written_by_torch_is_refused(tmp_path):
    """A crash can leave optimizer.pt short or zero-filled beside a whole trainer_state.json;
    the resume then failed while loading it, on every retry."""
    whole = archive()
    for step, data in ((100, whole[:-30]), (150, bytes(len(whole))), (200, b"")):
        d = checkpoint(tmp_path, step)
        (d / "optimizer.pt").write_bytes(data)
        assert checkpoints.checkpoint_problem(d) == "optimizer.pt is not a whole torch.save archive"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("archive/other", b"x")
    d = checkpoint(tmp_path, 250)
    (d / "scheduler.pt").write_bytes(buf.getvalue())
    assert checkpoints.checkpoint_problem(d) == "scheduler.pt holds no data.pkl"
    d = checkpoint(tmp_path, 300)
    (d / "adapter_config.json").write_text("{")
    assert checkpoints.checkpoint_problem(d) == "adapter_config.json does not parse"
    assert checkpoints.latest_checkpoint(tmp_path, say=lambda line: None) is None


def test_a_fresh_start_puts_an_earlier_runs_checkpoints_out_of_reach(tmp_path):
    """A finished run's step 900 used to be what `--resume` picked after a new attempt in
    the same folder had reached step 50: the highest step won, whoever wrote it."""
    checkpoint(tmp_path, 900)
    checkpoint(tmp_path, 450)
    assert checkpoints.set_aside(tmp_path, "20261130-000000") == 2
    assert checkpoints.latest_checkpoint(tmp_path) is None
    assert (tmp_path / "previous-20261130-000000" / "checkpoint-900" / "adapter_model.safetensors").exists()
    checkpoint(tmp_path, 50)                                        # the new attempt's own
    assert checkpoints.latest_checkpoint(tmp_path).name == "checkpoint-50"
    assert checkpoints.set_aside(tmp_path / "nothing-here") == 0


def test_the_command_line_gives_a_driver_the_trainers_answer(tmp_path):
    def run(*args):
        return subprocess.run([sys.executable, str(REPO / "scripts" / "checkpoints.py"), *args], capture_output=True, text=True)
    assert run("latest", str(tmp_path)).returncode == 1
    (tmp_path / "checkpoint-50").mkdir()
    for name in checkpoints.CHECKPOINT_COMPLETE:                    # what the drivers used to accept
        (tmp_path / "checkpoint-50" / name).touch()
    r = run("latest", str(tmp_path))
    assert r.returncode == 1 and r.stdout == "" and "ignoring incomplete" in r.stderr
    assert run("problem", str(tmp_path / "checkpoint-50")).returncode == 1
    good = checkpoint(tmp_path, 100)
    r = run("latest", str(tmp_path))
    assert r.returncode == 0 and r.stdout.strip() == str(good)
    assert run("problem", str(good)).returncode == 0 and run("nonsense").returncode == 2


def test_every_trainer_asks_the_one_test():
    for rel in GRPO_TRAINERS:
        src = (REPO / rel).read_text(encoding="utf-8")
        assert "from checkpoints import (CHECKPOINT_COMPLETE, checkpoint_complete, checkpoint_problem," in src, rel
        assert "def checkpoint_problem" not in src and "def latest_checkpoint" not in src, rel


def test_a_fresh_start_in_every_trainer_sets_checkpoints_aside_and_an_inspection_touches_nothing():
    for rel in GRPO_TRAINERS:
        src = (REPO / rel).read_text(encoding="utf-8")
        fresh = src.index("    elif not args.inspect:\n        # A fresh start into a used directory.")
        assert src.index("moved = set_aside(out_dir, stamp)", fresh) > fresh, rel
        resume = src.index("resume_from = latest_checkpoint(out_dir)")
        clear = src.index("for stale in (STOP_FILE, PAUSED_MARKER):")
        assert resume < clear, rel                                   # a resume is checked before anything is cleared
        assert src[:clear].rstrip().endswith("reads, and must not cancel a stop that someone has asked for."), rel
        assert "    if not args.inspect:\n        # Only a run that is going to train takes the folder over." in src, rel


def test_an_inspection_of_an_unusable_resume_leaves_a_pending_stop_alone(tmp_path):
    """`--resume --inspect 1` on a folder with nothing to resume deleted STOP and PAUSED on
    its way to the error, which cancelled a stop an operator had asked for."""
    adapter, run = tmp_path / "adapter", tmp_path / "run"
    adapter.mkdir()
    run.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (run / "STOP").touch()
    (run / "PAUSED").touch()
    for rel in GRPO_TRAINERS[:2]:
        r = subprocess.run([sys.executable, str(REPO / rel), "--model", "qwen3.5-4b", "--adapter", str(adapter),
                            "--out-dir", str(run), "--resume", "--inspect", "1"], capture_output=True, text=True)
        assert r.returncode != 0 and "no complete checkpoint" in r.stderr, (rel, r.stderr[-300:])
        assert (run / "STOP").exists() and (run / "PAUSED").exists(), rel
