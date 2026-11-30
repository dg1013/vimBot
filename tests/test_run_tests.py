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
        assert s.startswith("scripts/") and list((REPO / s).glob("test_*.py")), s
    with_tests = {p.parent.name for p in (REPO / "scripts").glob("*/test_*.py")}
    assert {s.split("/", 1)[1] for s in suites[1:]} == with_tests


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
