"""Tests for src/evaluate.py's scoring and its execution log.

Pins the 2026-09-05 fix: in predictions mode a case with no prediction is a
failure, never a silent fall-through to the gold command (which would have let
a model that fails to parse on every row score 100%).

Also pins the execution log: scoring is the only place that sees what vim
actually did, so those details have to leave `score()` and reach disk, or
every consumer has to re-run the split through vim to get them back.
"""

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from evaluate import score, vim_error_code, write_exec_log  # noqa: E402

EVALUATE = REPO / "src" / "evaluate.py"
CASES = [
    {"id": "a", "category": "substitute", "instruction": "x", "mode": "ex",
     "buffer_before": "foo\nfoo\n", "gold_command": "%s/foo/bar/",
     "buffer_after": "bar\nbar\n"},
    {"id": "b", "category": "line-ops", "instruction": "y", "mode": "ex",
     "buffer_before": "one\ntwo\n", "gold_command": "1d",
     "buffer_after": "two\n"},
]


def test_gold_self_check_scores_everything():
    r = score(CASES)
    assert (r["n"], r["n_valid"], r["n_match"]) == (2, 2, 2)
    assert r["per_cat"] == {"substitute": [1, 1, 1], "line-ops": [1, 1, 1]}
    assert r["failures"] == []


def verdict(entry):
    """The judgement half of a per_case row, without the execution detail."""
    return {k: entry[k] for k in ("command", "mode", "valid", "match", "timeout")}


def test_wrong_prediction_is_valid_but_not_a_match():
    r = score(CASES, {"a": {"command": "%s/foo/baz/"},
                      "b": {"command": "1d"}})
    assert r["n_match"] == 1 and r["n_valid"] == 2
    assert verdict(r["per_case"]["a"]) == {"command": "%s/foo/baz/", "mode": "ex",
                                           "valid": True, "match": False,
                                           "timeout": False}


def test_absent_prediction_is_a_failure_not_the_gold():
    r = score(CASES, {"b": {"command": "1d"}})   # nothing for "a"
    assert r["n_match"] == 1 and r["n_valid"] == 1
    assert r["per_case"]["a"]["command"] is None
    assert r["per_case"]["a"]["match"] is False
    assert r["failures"][0][0] == "a" and r["failures"][0][1] is None


def test_invalid_prediction_is_neither():
    r = score(CASES, {"a": {"command": "%s/unclosed"},
                      "b": {"command": "1d"}})
    assert verdict(r["per_case"]["a"]) == {"command": "%s/unclosed", "mode": "ex",
                                           "valid": False, "match": False,
                                           "timeout": False}


def test_prediction_mode_overrides_the_case_mode():
    r = score(CASES, {"b": {"command": "dd", "mode": "keys"},
                      "a": {"command": "%s/foo/bar/"}})
    assert r["per_case"]["b"]["mode"] == "keys" and r["per_case"]["b"]["match"]


def test_cli_exit_code_follows_exec_match(tmp_path):
    cases = tmp_path / "c.jsonl"
    cases.write_text("".join(json.dumps(c) + "\n" for c in CASES), encoding="utf-8")
    ok = subprocess.run([sys.executable, str(EVALUATE), "--cases", str(cases)],
                        capture_output=True, text=True)
    assert ok.returncode == 0 and "exec_match  2/2" in ok.stdout
    preds = tmp_path / "p.jsonl"
    preds.write_text(json.dumps({"id": "b", "command": "1d"}) + "\n", encoding="utf-8")
    bad = subprocess.run([sys.executable, str(EVALUATE), "--cases", str(cases),
                          "--predictions", str(preds)], capture_output=True, text=True)
    assert bad.returncode == 1
    assert "exec_match  1/2" in bad.stdout and "NO PREDICTION" in bad.stdout


def test_cli_fails_on_a_case_file_with_no_cases(tmp_path):
    """0 matches of 0 cases counted as every case matching: the gold self-check passed on an
    empty file, and so would CI on a dataset that failed to build."""
    for name, text in (("empty.jsonl", ""), ("blank.jsonl", "\n  \n\n")):
        cases = tmp_path / name
        cases.write_text(text, encoding="utf-8")
        p = subprocess.run([sys.executable, str(EVALUATE), "--cases", str(cases)], capture_output=True, text=True)
        assert p.returncode == 1 and "no cases, so nothing was checked" in p.stderr and "exec_match" not in p.stdout
        preds = tmp_path / "p.jsonl"
        preds.write_text(json.dumps({"id": "a", "command": "1d"}) + "\n", encoding="utf-8")
        p = subprocess.run([sys.executable, str(EVALUATE), "--cases", str(cases), "--predictions", str(preds)],
                           capture_output=True, text=True)
        assert p.returncode == 1 and "no cases" in p.stderr


# --- execution log --------------------------------------------------------

def test_score_keeps_what_vim_did_not_just_the_verdict():
    """Without this, error analysis has to re-run every prediction
    through the sandbox to recover the buffer and the error code."""
    r = score(CASES, {"a": {"command": "%s/foo/baz/"}, "b": {"command": "1d"}})
    a = r["per_case"]["a"]
    assert a["buffer_after"] is not None
    assert a["buffer_after"].splitlines() == ["baz", "baz"]
    assert a["return_code"] == 0 and a["error"] == "" and a["stderr"] == ""


def test_a_vim_error_reaches_the_row_as_a_code():
    r = score(CASES, {"a": {"command": "%s/nomatch/x/"}, "b": {"command": "1d"}})
    a = r["per_case"]["a"]
    assert a["valid"] is False and a["error"] == "E486"
    assert "E486" in a["stderr"]


def test_a_screened_command_says_so_instead_of_looking_like_a_vim_error():
    r = score(CASES, {"a": {"command": "w! /tmp/vimbot-should-not-exist"}})
    a = r["per_case"]["a"]
    assert a["blocked"] and a["valid"] is False and a["return_code"] is None


def test_a_nul_in_one_prediction_does_not_abort_the_others():
    # 2026-09-22: an ex command holding a NUL made run_vim raise (argv cannot
    # carry one), and the whole score() call died with it. It is now one
    # invalid row among scored ones -- and never a match.
    r = score(CASES, {"a": {"command": "%s/foo/bar/\x00"}, "b": {"command": "1d"}})
    a = r["per_case"]["a"]
    assert a["valid"] is False and a["match"] is False and "NUL" in a["stderr"]
    assert r["n"] == 2 and r["n_match"] == 1 and r["per_case"]["b"]["match"] is True


def test_cli_scores_a_predictions_file_holding_a_nul(tmp_path):
    cases = tmp_path / "c.jsonl"
    cases.write_text("".join(json.dumps(c) + "\n" for c in CASES), encoding="utf-8")
    preds = tmp_path / "p.jsonl"
    preds.write_text(json.dumps({"id": "a", "command": "%s/foo/bar/\x00"}) + "\n"
                     + json.dumps({"id": "b", "command": "1d"}) + "\n", encoding="utf-8")
    p = subprocess.run([sys.executable, str(EVALUATE), "--cases", str(cases),
                        "--predictions", str(preds)], capture_output=True, text=True)
    assert "Traceback" not in p.stderr
    assert p.returncode == 1 and "exec_match  1/2" in p.stdout


def test_vim_error_code_reads_the_code_not_the_message():
    assert vim_error_code("E486: Pattern not found: nomatch") == "E486"
    assert vim_error_code("E486: Pattern not found", timed_out=True) == "TIMEOUT"
    assert vim_error_code("") == "" and vim_error_code(None) == ""
    assert vim_error_code("Error detected while processing") == ""


def test_exec_log_is_one_row_per_case_in_case_order(tmp_path):
    r = score(CASES, {"a": {"command": "%s/foo/baz/"}, "b": {"command": "1d"}})
    out = tmp_path / "exec_test.jsonl"
    assert write_exec_log(str(out), CASES, r) == 2
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert [x["id"] for x in rows] == [c["id"] for c in CASES]
    # category rides along so the log slices by cell without a join
    assert [x["category"] for x in rows] == ["substitute", "line-ops"]
    assert rows[0]["match"] is False and rows[1]["match"] is True


def test_exec_log_records_the_missing_prediction_too(tmp_path):
    """A row the model never answered is a failure with a reason, not a gap."""
    r = score(CASES, {"b": {"command": "1d"}})
    out = tmp_path / "exec.jsonl"
    assert write_exec_log(str(out), CASES, r) == 2
    rows = {json.loads(x)["id"]: json.loads(x)
            for x in out.read_text(encoding="utf-8").splitlines()}
    assert rows["a"]["command"] is None and rows["a"]["buffer_after"] is None
    assert rows["a"]["stderr"] == "no prediction"


def test_cli_writes_the_exec_log_beside_the_scores(tmp_path):
    cases = tmp_path / "c.jsonl"
    cases.write_text("".join(json.dumps(c) + "\n" for c in CASES), encoding="utf-8")
    preds = tmp_path / "p.jsonl"
    preds.write_text(json.dumps({"id": "a", "command": "%s/foo/bar/"}) + "\n"
                     + json.dumps({"id": "b", "command": "1d"}) + "\n", encoding="utf-8")
    log = tmp_path / "exec.jsonl"
    p = subprocess.run([sys.executable, str(EVALUATE), "--cases", str(cases),
                        "--predictions", str(preds), "--exec-log", str(log)],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert "exec_match  2/2" in p.stdout          # the log stays off stdout
    rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2 and all(x["match"] for x in rows)


def test_an_ex_error_never_matches_even_on_the_expected_buffer():
    # The target is the unchanged text: a substitute that finds nothing errors
    # (E486) and leaves exactly that, which must not score as a match.
    case = {"id": "u", "category": "substitute", "instruction": "x", "mode": "ex",
            "buffer_before": "hello\n", "gold_command": "s/hello/hello/",
            "buffer_after": "hello\n"}
    r = score([case], {"u": {"command": "s/zzz/q/"}})
    e = r["per_case"]["u"]
    assert (e["valid"], e["match"], e["error"]) == (False, False, "E486")


def test_doing_nothing_does_not_solve_a_carriage_return_row():
    case = {"id": "cr", "category": "whitespace", "instruction": "x", "mode": "ex",
            "buffer_before": "one\r\ntwo\r\nthree\n", "gold_command": "%s/\\r//g",
            "buffer_after": "one\ntwo\nthree\n"}
    assert score([case])["n_match"] == 1                                   # the gold still does
    for pred in ({"command": "%s/zzz/y/ge"}, {"command": "0", "mode": "keys"}, {"command": "s/zzz/q/"}):
        assert score([case], {"cr": pred})["n_match"] == 0, pred


# ------------------------------------------------- one verdict per id (2026-11-30)

TWINS = [dict(CASES[0]), dict(CASES[1], id="a", gold_command="2d")]     # one id, one right and one wrong


def test_a_repeated_case_id_is_refused_before_anything_runs():
    """The totals counted rows and the verdicts were kept by id. Two rows under one id,
    one right and one wrong, scored 1 of 2, and the log written from the same result
    held the second row's failure twice: 0 of 2."""
    import pytest
    from evaluate import duplicate_ids
    assert duplicate_ids(TWINS) == ["a"] and duplicate_ids(CASES) == []
    assert duplicate_ids(TWINS + TWINS) == ["a"]                        # named once, however often it repeats
    with pytest.raises(ValueError, match="1 case id on more than one row \\('a'\\)"):
        score(TWINS)


def test_cli_refuses_a_repeated_id_in_either_file(tmp_path):
    cases, twins, log = tmp_path / "cases.jsonl", tmp_path / "twins.jsonl", tmp_path / "exec.jsonl"
    cases.write_text("".join(json.dumps(c) + "\n" for c in CASES))
    twins.write_text("".join(json.dumps(c) + "\n" for c in TWINS))
    p = subprocess.run([sys.executable, str(EVALUATE), "--cases", str(twins), "--exec-log", str(log)],
                       capture_output=True, text=True)
    assert p.returncode == 1 and "1 id(s) on more than one row ('a')" in p.stderr and "nothing was scored" in p.stderr
    assert not log.exists() and "exec_match" not in p.stdout
    preds = tmp_path / "preds.jsonl"
    preds.write_text("".join(json.dumps({"id": i, "command": c}) + "\n"
                             for i, c in (("a", "%s/foo/bar/"), ("b", "1d"), ("a", "1d"))))
    p = subprocess.run([sys.executable, str(EVALUATE), "--cases", str(cases), "--predictions", str(preds)],
                       capture_output=True, text=True)
    assert p.returncode == 1 and "answered more than once ('a')" in p.stderr and "exec_match" not in p.stdout


def test_a_reader_stops_in_a_folder_that_is_part_way_through_being_replaced(tmp_path):
    """Files published as a set leave a journal beside them until the last one is in
    place. Read before that, one file of the new set sits beside another of the old."""
    import pytest
    from evaluate import UNFINISHED_SET, load_jsonl
    cases = tmp_path / "test.jsonl"
    cases.write_text("".join(json.dumps(c) + "\n" for c in CASES))
    assert [c["id"] for c in load_jsonl(str(cases))] == ["a", "b"]
    (tmp_path / UNFINISHED_SET).write_text('{"files": {}}')
    with pytest.raises(SystemExit, match="part-way through being replaced"):
        load_jsonl(str(cases))
    with pytest.raises(SystemExit, match="part-way through being replaced"):
        load_jsonl(cases)                                               # a Path reads the same
    p = subprocess.run([sys.executable, str(EVALUATE), "--cases", str(cases)], capture_output=True, text=True)
    assert p.returncode == 1 and "refresh_splits.py" in p.stderr and "exec_match" not in p.stdout
    (tmp_path / UNFINISHED_SET).unlink()
    assert len(load_jsonl(str(cases))) == 2


def _ids(rows):
    return [r["id"] for r in rows]


def test_a_set_published_between_the_two_reads_is_read_again_whole(tmp_path, monkeypatch):
    """A refresh that moves a row from train to val, start to finish between reading
    train and reading val, used to leave that row in both: the old train file beside the
    new val file. Nothing in either read was part-way through being replaced."""
    import evaluate
    sys.path.insert(0, str(REPO / "scripts"))
    import fileset
    row = lambda i: json.dumps({"id": i}) + "\n"                         # noqa: E731
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text(row("a") + row("b") + row("c"))
    val.write_text(row("d"))
    real, reads = evaluate.load_jsonl, []

    def read_then_refresh(path):
        rows = real(path)
        reads.append(Path(path).name)
        if len(reads) == 1:
            with fileset.locked(tmp_path):
                fileset.publish(tmp_path, {"train.jsonl": row("a") + row("b"), "val.jsonl": row("c") + row("d")})
        return rows

    monkeypatch.setattr(evaluate, "load_jsonl", read_then_refresh)
    got_train, got_val = evaluate.load_jsonl_set(str(train), str(val))
    assert (_ids(got_train), _ids(got_val)) == (["a", "b"], ["c", "d"])
    assert not set(_ids(got_train)) & set(_ids(got_val))
    assert reads == ["train.jsonl", "val.jsonl", "train.jsonl", "val.jsonl"]


def test_files_that_never_hold_still_stop_the_read(tmp_path, monkeypatch):
    import pytest
    import evaluate
    path = tmp_path / "train.jsonl"
    path.write_text('{"id": "a"}\n')
    real = evaluate.load_jsonl

    def read_then_rewrite(p):
        rows = real(p)
        path.write_text(path.read_text() + '{"id": "x"}\n')
        return rows

    monkeypatch.setattr(evaluate, "load_jsonl", read_then_rewrite)
    with pytest.raises(SystemExit, match="kept changing while being read"):
        evaluate.load_jsonl_set(str(path), attempts=3)
    monkeypatch.setattr(evaluate, "load_jsonl", real)
    assert evaluate.load_jsonl_set(str(path)) == [real(str(path))]
