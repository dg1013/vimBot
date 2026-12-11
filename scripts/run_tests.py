#!/usr/bin/env python3
"""Run every test suite in the repo, each in its own pytest process.

The suites are `tests/` and each folder under `scripts/`, at any depth and
`scripts/` itself included, that holds test files of its own. They do not run
as one pytest session: experiment folders reuse module names (two
`test_serve.py`, several `report.py` that a test imports by its bare name),
and collected together one folder's module stands in for another's. One
process per suite gives each its own modules, as its tests are written to run.
A folder's suite is its own test files, not its subfolders', which are suites
of their own, so every file runs once.

The GPU is hidden from the tests (they are model-free) unless
CUDA_VISIBLE_DEVICES is already set. Exit status 0 when every suite passes,
a suite whose tests all skip included, whether each test skips itself or a
file skips whole at import because a package it needs is not installed; 1
when any fails, errors or has no test to run or skip.

    python scripts/run_tests.py                       # every suite
    python scripts/run_tests.py scripts/serve tests   # these suites
    python scripts/run_tests.py --jobs 8 --list
"""
import argparse
import concurrent.futures as cf
import os
import pathlib
import re
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[1]
COUNTS = ("passed", "failed", "skipped", "errors", "error", "xfailed", "xpassed", "deselected")


PATTERNS = ("test_*.py", "*_test.py")        # the files pytest collects by default


def own_tests(folder):
    """The test files directly in `folder`, not in its subfolders."""
    return sorted({p for pattern in PATTERNS for p in pathlib.Path(folder).glob(pattern) if p.is_file()})


def discover(repo=REPO):
    """`tests/`, then every folder under `scripts/` that holds test files of its own, at any
    depth, sorted."""
    suites = ["tests"] if (repo / "tests").is_dir() else []
    folders = {p.parent for pattern in PATTERNS for p in (repo / "scripts").rglob(pattern)
               if p.is_file() and "__pycache__" not in p.parts}
    return suites + sorted(str(f.relative_to(repo)) for f in folders)


def targets(suite, repo=REPO):
    """What a suite's pytest process is given. `tests/` is one session, as it was written to be.
    Any other folder gives its own test files: its subfolders are suites of their own, so a
    file in one would otherwise run twice. Anything else is passed as named."""
    path = pathlib.Path(suite)
    path = path if path.is_absolute() else repo / path
    if path.is_dir() and path.resolve() != (repo / "tests").resolve():
        files = own_tests(path)
        if files:
            return [str(f.relative_to(repo)) if f.is_relative_to(repo) else str(f) for f in files]
    return [str(suite)]


def counts(text):
    """The numbers in pytest's last summary line, `error` folded into `errors`."""
    lines = [l for l in text.splitlines() if re.search(r"\b(passed|failed|skipped|errors?|no tests ran)\b", l)]
    found = {k: int(n) for n, k in re.findall(r"(\d+) (%s)\b" % "|".join(COUNTS), lines[-1] if lines else "")}
    if "error" in found:
        found["errors"] = found.pop("error") + found.get("errors", 0)
    return found


NO_TESTS = 5                                 # pytest's exit status when it collected no test


def suite_passes(rc, found):
    """Whether a suite's pytest process counts as a pass. Status 0 does. So does a suite that
    collected nothing because its files skipped whole at import, as a test file does when it
    asks for a package that is not installed before it defines its tests: pytest counts the
    skips and still exits with NO_TESTS. A suite that holds no test at all exits the same
    way, counts no skip, and is not a pass."""
    return rc == 0 or (rc == NO_TESTS and found.get("skipped", 0) > 0)


def run(suite, env, repo=REPO):
    t0 = time.monotonic()
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfE",
                           *targets(suite, repo)], cwd=repo, env=env, capture_output=True, text=True)
    text = done.stdout + done.stderr
    found = counts(text)
    return {"suite": suite, "rc": done.returncode, "seconds": round(time.monotonic() - t0, 1),
            "ok": suite_passes(done.returncode, found), **found, "output": text}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("suites", nargs="*", help="folders or files to run (default: every suite)")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="suites at a time")
    ap.add_argument("--list", action="store_true", help="print the suites and exit")
    args = ap.parse_args(argv)
    suites = args.suites or discover()
    if args.list:
        print("\n".join(suites))
        return 0
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    results = []
    with cf.ThreadPoolExecutor(max(1, args.jobs)) as ex:
        for r in ex.map(lambda s: run(s, env), suites):
            results.append(r)
            print("%s  %-36s %s  [%.0f s]" % ("ok  " if r["ok"] else "FAIL", r["suite"],
                                              ", ".join("%d %s" % (r[k], k) for k in COUNTS if r.get(k)) or
                                              "rc %d" % r["rc"], r["seconds"]), flush=True)
    bad = [r for r in results if not r["ok"]]
    for r in bad:
        print("\n==== %s (rc %d)\n%s" % (r["suite"], r["rc"], "\n".join(r["output"].splitlines()[-40:])))
    total = {k: sum(r.get(k, 0) for r in results) for k in ("passed", "failed", "skipped", "errors")}
    print("\n%d suites: %s; %d failed" % (len(results), ", ".join("%d %s" % (v, k) for k, v in total.items()),
                                          len(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
