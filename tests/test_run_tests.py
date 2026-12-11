"""Tests for scripts/run_tests.py, the one entry point for every suite: it finds
the suites, runs each in its own process, and fails when any suite does."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import run_tests as T  # noqa: E402


def test_the_suites_are_tests_then_every_scripts_folder_with_tests():
    suites = T.discover()
    assert suites[0] == "tests" and suites[1:] == sorted(suites[1:])
    for s in suites[1:]:
        assert (s == "scripts" or s.startswith("scripts/")) and T.own_tests(REPO / s), s
    with_tests = {str(p.parent.relative_to(REPO)) for p in (REPO / "scripts").rglob("test_*.py")
                  if "__pycache__" not in p.parts}
    assert set(suites[1:]) == with_tests


def test_suites_are_found_at_every_depth_and_each_file_runs_once(tmp_path):
    """Only scripts/<folder>/test_*.py was found: a test beside the scripts, or two folders
    down, never ran. Given as folders, a parent's suite would also run its subfolders' files,
    which are suites of their own."""
    import os
    for rel in ("scripts/test_root.py", "scripts/tools/test_tools.py", "scripts/tools/nested/test_demo.py",
                "scripts/tools/nested/deeper/demo_test.py", "tests/test_top.py"):
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("def test_%s():\n    pass\n" % f.stem)
    (tmp_path / "scripts" / "notes").mkdir()                              # no tests of its own: no suite
    (tmp_path / "scripts" / "notes" / "helper.py").write_text("x = 1\n")
    suites = T.discover(tmp_path)
    assert suites == ["tests", "scripts", "scripts/tools", "scripts/tools/nested", "scripts/tools/nested/deeper"]
    assert T.targets("scripts/tools", tmp_path) == ["scripts/tools/test_tools.py"]
    assert T.targets("tests", tmp_path) == ["tests"]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    results = [T.run(s, env, tmp_path) for s in suites]
    assert all(r["ok"] for r in results) and [r.get("passed") for r in results] == [1, 1, 1, 1, 1]


def test_counts_read_pytests_summary_line():
    assert T.counts("...\n3 passed, 1 skipped in 0.12s\n") == {"passed": 3, "skipped": 1}
    assert T.counts("FAILED x\n1 failed, 2 passed, 1 error in 1.0s") == {"failed": 1, "passed": 2, "errors": 1}
    assert T.counts("no tests ran in 0.01s") == {}


def test_one_failing_or_empty_suite_fails_the_run(tmp_path, capsys):
    for name, body in (("good", "def test_ok():\n    assert True\n"), ("bad", "def test_no():\n    assert False\n")):
        (tmp_path / name).mkdir()
        (tmp_path / name / ("test_%s.py" % name)).write_text(body)
    (tmp_path / "empty").mkdir()
    assert T.main([str(tmp_path / "good")]) == 0
    assert T.main([str(tmp_path / "good"), str(tmp_path / "bad")]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "test_no" in out and "1 failed" in out
    assert T.main([str(tmp_path / "empty")]) == 1                # collects nothing: not a pass
    # A suite whose one file skips whole at import, for want of a package, collects nothing
    # either. Its tests all skipped, which is a pass, as it is when each test skips itself.
    (tmp_path / "skips").mkdir()
    (tmp_path / "skips" / "test_skips.py").write_text(
        'import pytest\n\nabsent = pytest.importorskip("a_package_that_is_not_installed")\n\n\n'
        "def test_needs_it():\n    assert absent\n")
    capsys.readouterr()
    assert T.main([str(tmp_path / "skips")]) == 0
    out = capsys.readouterr().out
    assert "1 skipped" in out and "FAIL" not in out and "1 suites: 0 passed, 0 failed, 1 skipped" in out
    assert T.main([str(tmp_path / "skips"), str(tmp_path / "empty")]) == 1
