#!/usr/bin/env python3
"""Which checkpoint a run may resume from: one answer for the trainers and for the drivers.

    python3 scripts/checkpoints.py latest <run folder>    the newest complete checkpoint, or exit 1
    python3 scripts/checkpoints.py problem <checkpoint>   why it cannot be resumed from (exit 1), or nothing

transformers writes a checkpoint straight into checkpoint-<step>/ with no
staging directory: adapter first, optimizer and scheduler, RNG state, and
trainer_state.json LAST. A kill inside that write (a driver's watchdog, or a
reboot) leaves a directory the Trainer cannot resume from. So a checkpoint
counts only when its last file exists, parses, and names the step its folder
does, and when its adapter is a whole safetensors file: the header reads, and
the file is as long as the header says its tensors are.

The training state counts too. Given a checkpoint without optimizer.pt or
scheduler.pt, transformers resumes at the recorded step with a fresh optimizer
and a schedule started over, and without rng_state.pth it draws new random
numbers; it says so at most in an info line. Every trainer here saves all three
(one process, no DeepSpeed, no `save_only_model`), so a checkpoint without them
was not written whole. Each is a torch.save zip archive whose index sits at the
end of the file, so one cut short or zero-filled by a crash has no index and is
refused here, not when the resume loads it, again on every retry.

The shell drivers used to decide between `--resume` and a fresh start by
looking for two file names. That is a weaker test than the trainer's, so a
driver could pass `--resume` for a checkpoint the trainer then refused, again
on every retry. They ask this module now, and so does every trainer.

`set_aside` is for a fresh start in a folder an earlier run used: its
checkpoints move to previous-<time>/, where they are kept, and where a later
`--resume` of the new run cannot take the old run's step 900 for its own.

Standard library only, so a driver can ask without loading the training stack.
"""
import json
import pathlib
import sys
import time
import zipfile

# What a resume needs: the adapter and its config, the optimizer, the learning-rate
# schedule and the random state, and trainer_state.json, written last.
TRAINING_STATE = ("optimizer.pt", "scheduler.pt", "rng_state.pth")
CHECKPOINT_COMPLETE = ("trainer_state.json", "adapter_model.safetensors", "adapter_config.json") + TRAINING_STATE


def checkpoint_step(path) -> int:
    return int(pathlib.Path(path).name.split("-")[-1])


def adapter_problem(path):
    """Why a saved adapter is not a whole safetensors file, or None if it is."""
    path = pathlib.Path(path)
    try:
        size = path.stat().st_size
        with open(path, "rb") as fh:
            head = fh.read(8)
            n = int.from_bytes(head, "little")
            if len(head) < 8 or n <= 0 or 8 + n > size:
                return "%s is cut off inside its header (%d bytes)" % (path.name, size)
            header = json.loads(fh.read(n).decode("utf-8"))
        ends = [t["data_offsets"][1] for name, t in header.items() if name != "__metadata__"]
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        return "%s does not read as safetensors" % path.name
    if not ends:
        return "%s holds no tensors" % path.name
    if 8 + n + max(ends) > size:
        return "%s is cut off: %d of %d bytes" % (path.name, size, 8 + n + max(ends))
    return None


def archive_problem(path):
    """Why a file torch.save wrote is not whole, or None if it is: its zip index reads
    and names the pickle torch.save puts in every archive."""
    path = pathlib.Path(path)
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
    except (OSError, zipfile.BadZipFile, ValueError):
        return "%s is not a whole torch.save archive" % path.name
    if not any(name.rsplit("/", 1)[-1] == "data.pkl" for name in names):
        return "%s holds no data.pkl" % path.name
    return None


def checkpoint_problem(path):
    """Why `checkpoint-<step>/` cannot be resumed from, or None if it can."""
    path = pathlib.Path(path)
    missing = [name for name in CHECKPOINT_COMPLETE if not (path / name).exists()]
    if missing:
        return "missing %s" % ", ".join(missing)
    try:
        step = json.loads((path / "trainer_state.json").read_text(
            encoding="utf-8")).get("global_step")
    except (OSError, ValueError, AttributeError):
        return "trainer_state.json does not parse"
    if step != checkpoint_step(path):
        return "trainer_state.json is for step %s" % step
    try:
        json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "adapter_config.json does not parse"
    for name in TRAINING_STATE:
        problem = archive_problem(path / name)
        if problem:
            return problem
    return adapter_problem(path / "adapter_model.safetensors")


def checkpoint_complete(path) -> bool:
    return checkpoint_problem(path) is None


def latest_checkpoint(out_dir, say=print):
    """The newest COMPLETE `checkpoint-<step>/` under out_dir, or None. An
    incomplete newer one is reported and skipped, never deleted."""
    found = sorted((d for d in pathlib.Path(out_dir).glob("checkpoint-*")
                    if d.is_dir() and d.name.split("-")[-1].isdigit()),
                   key=lambda d: int(d.name.split("-")[-1]))
    newest = None
    for d in found:
        problem = checkpoint_problem(d)
        if problem:
            say("ignoring incomplete %s (%s)" % (d, problem))
        else:
            newest = d
    return newest


def set_aside(out_dir, stamp=None):
    """Move an earlier run's checkpoints out of a folder a new run is starting in.
    Returns how many moved; they are kept under previous-<stamp>/."""
    out_dir = pathlib.Path(out_dir)
    old = sorted(d for d in out_dir.glob("checkpoint-*") if d.is_dir())
    if not old:
        return 0
    dest = out_dir / ("previous-%s" % (stamp or time.strftime("%Y%m%d-%H%M%S")))
    dest.mkdir(parents=True, exist_ok=True)
    for d in old:
        d.rename(dest / d.name)
    return len(old)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 2 and argv[0] == "latest":
        found = latest_checkpoint(argv[1], say=lambda line: print(line, file=sys.stderr))
        if found is None:
            return 1
        print(found)
        return 0
    if len(argv) == 2 and argv[0] == "problem":
        problem = checkpoint_problem(argv[1])
        if problem:
            print(problem)
            return 1
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
