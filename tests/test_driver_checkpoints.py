"""The experiment drivers ask the trainer's own test which checkpoint a run can resume from.

Each driver used to decide for itself: a checkpoint folder counted once two file
names existed in it. The trainer asks more (a state file that parses and names
the folder's step, an adapter that is whole), so on a checkpoint torn in the
write a driver chose `--resume` again and again, and the trainer refused it
each time. Both now go through `scripts/checkpoints.py`.
"""
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CKPT = REPO / "scripts" / "checkpoints.py"
DRIVERS = ("scripts/grpo_discount/run.sh", "scripts/grpo_penalty/run.sh", "scripts/grpo_sft_gated/run.sh",
           "scripts/grpo_sft_gated_2ep/run.sh", "scripts/distill_followup/run.sh", "scripts/grpo_opd/run.sh",
           "scripts/nearcliff_grpo/run_nearcliff.sh", "scripts/ask_grpo/launch.sh")


def test_every_driver_asks_the_one_test():
    for rel in DRIVERS:
        src = (REPO / rel).read_text(encoding="utf-8")
        assert 'CKPT="$PWD/scripts/checkpoints.py"' in src and 'python3 "$CKPT" latest' in src, rel
        assert '-f "$d/trainer_state.json"' not in src and "ls -d" not in src, rel


def test_the_test_a_driver_runs_says_no_to_a_checkpoint_the_trainer_would_refuse(tmp_path):
    """What a driver's `python3 "$CKPT" latest <run>` answers: status 0 and the folder, or
    status 1 when nothing there can be resumed from."""
    head = json.dumps({"w": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}).encode()
    whole = len(head).to_bytes(8, "little") + head + bytes(4)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("archive/data.pkl", b"made-up")

    def checkpoint(step, state, adapter):
        d = tmp_path / ("checkpoint-%d" % step)
        d.mkdir()
        (d / "trainer_state.json").write_text(state)
        (d / "adapter_model.safetensors").write_bytes(adapter)
        (d / "adapter_config.json").write_text("{}")
        for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
            (d / name).write_bytes(buf.getvalue())
        return d

    def latest():
        return subprocess.run([sys.executable, str(CKPT), "latest", str(tmp_path)], capture_output=True, text=True)

    assert latest().returncode == 1                                    # an empty run folder
    torn = checkpoint(100, '{"global_step": 1', whole)                 # the state file cut off in its write
    assert torn.is_dir() and latest().returncode == 1                  # both file names exist: the old test said yes
    good = checkpoint(50, '{"global_step": 50}', whole)
    done = latest()
    assert done.returncode == 0 and done.stdout.strip() == str(good)   # the earlier, whole one
    checkpoint(150, '{"global_step": 150}', whole[:-2])                # an adapter cut short
    assert latest().stdout.strip() == str(good)
