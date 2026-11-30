#!/usr/bin/env python3
"""Publish a set of files that only make sense together.

The three split files are one such set: a row moved from test to train has to
leave one file and reach the other, or it sits on both sides of the boundary.
Moving three files into place is three steps, so a run killed between two of
them would leave half of the new set beside half of the old one.

`publish` therefore stages every file, records the set it is about to publish
in a journal, and only then moves the files. A run killed part-way leaves the
journal behind, and `recover` finishes that same publication. The tools that
write a set run `recover` before they read the folder. `evaluate.load_jsonl`,
which the trainers, the baseline and the evaluator read case files with, stops
while the journal is there; a tool that reads the files its own way does not
see it. The files being replaced are copied to `.previous/` first: one step
back, kept until the next publication, and itself swapped in whole.

`locked` holds the folder for one writer from its first read to its last move.
A second writer stops with a message; it does not wait and then work from a
state the first one has just replaced.

Standard library only.
"""
import contextlib
import fcntl
import hashlib
import json
import os
import pathlib
import shutil

JOURNAL = ".publish.json"
LOCK = ".publish.lock"
PREVIOUS = ".previous"
STAGED = ".partial"


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_synced(path, text):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())


def sync_dir(dirpath):
    """Make the renames in a folder durable: its list of names has to reach the disk too."""
    try:
        fd = os.open(dirpath, os.O_RDONLY)
    except OSError:
        return                  # a platform that cannot open a folder has nothing to sync it with
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


@contextlib.contextmanager
def locked(dirpath):
    """One writer at a time in this folder. A second one stops instead of waiting."""
    d = pathlib.Path(dirpath)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / LOCK, "w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit("another run is writing %s (it holds %s); wait for it to finish" % (d, LOCK))
        yield


def pending(dirpath):
    """Is a publication in this folder unfinished?"""
    return (pathlib.Path(dirpath) / JOURNAL).exists()


def recover(dirpath):
    """Finish a publication that was interrupted, and clear staged files that were never
    published. Returns a line saying what it did, or None when there was nothing to do."""
    d = pathlib.Path(dirpath)
    journal = d / JOURNAL
    if not journal.exists():
        stale = sorted(p for p in d.glob("*" + STAGED) if p.is_file())
        for p in stale:
            p.unlink()
        return "removed %d staged file(s) from a run that stopped before publishing" % len(stale) if stale else None
    try:
        want = json.loads(journal.read_text(encoding="utf-8"))["files"]
    except (OSError, ValueError, KeyError, TypeError):
        raise SystemExit("%s does not parse, so the interrupted publication in %s cannot be finished. "
                         "Restore the set from %s or a backup, then remove it." % (journal, d, d / PREVIOUS))
    for name, sha in sorted(want.items()):
        final, staged = d / name, d / (name + STAGED)
        if staged.exists() and digest(staged) == sha:
            os.replace(staged, final)
        elif not (final.exists() and digest(final) == sha):
            raise SystemExit("an interrupted publication in %s cannot be finished: %s is neither the file that was "
                             "being replaced nor its replacement. Restore the set from %s or a backup, then remove %s."
                             % (d, name, d / PREVIOUS, journal))
    journal.unlink()
    sync_dir(d)
    return "finished an interrupted publication of %s" % ", ".join(sorted(want))


def publish(dirpath, contents, keep_previous=True):
    """Write every file of the set, then move them into place together.

    `contents` maps a file name in `dirpath` to its text. Nothing in the folder
    changes until every file is staged and the journal is written.
    """
    d = pathlib.Path(dirpath)
    d.mkdir(parents=True, exist_ok=True)
    if pending(d):
        raise SystemExit("%s holds an unfinished publication; run recover() first" % d)
    staged = {}
    for name, text in contents.items():
        staged[name] = d / (name + STAGED)
        write_synced(staged[name], text)
    if keep_previous:
        # The step back is a set too. It is built beside the one before and swapped in
        # whole, so a run killed here leaves the earlier step back or none, never a
        # folder with one file from each.
        building = d / (PREVIOUS + ".new")
        shutil.rmtree(building, ignore_errors=True)
        building.mkdir()
        for name in contents:
            if (d / name).exists():
                shutil.copy2(d / name, building / name)
        shutil.rmtree(d / PREVIOUS, ignore_errors=True)
        os.replace(building, d / PREVIOUS)
    tmp = d / (JOURNAL + ".tmp")
    write_synced(tmp, json.dumps({"files": {n: digest(p) for n, p in staged.items()}}, indent=1) + "\n")
    os.replace(tmp, d / JOURNAL)                # from here on the new set is the one that will be published
    sync_dir(d)
    for name, path in staged.items():
        os.replace(path, d / name)
    (d / JOURNAL).unlink()
    sync_dir(d)
