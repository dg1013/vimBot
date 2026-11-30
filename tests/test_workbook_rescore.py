"""Tests for exports/build_workbook.py's re-scoring of runs that kept no execution log.

The cache of re-scored rows must be the result of exactly the inputs at hand: a corrected
prediction or expected buffer is scored again, never answered from an older run. And a
prediction without a mode is scored in its case's mode, as the evaluator reads it.
"""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "exports"))

W = pytest.importorskip("build_workbook")

CASES = {"c1": {"id": "c1", "category": "substitute", "mode": "ex", "buffer_before": "cat\n",
                "buffer_after": "dog\n", "cursor": [1, 1]},
         "c2": {"id": "c2", "category": "keys-textobj", "mode": "keys", "buffer_before": "one two\n",
                "buffer_after": "two\n", "cursor": [1, 1]}}


def _run(tmp_path, monkeypatch, preds):
    monkeypatch.setattr(W, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(W, "CACHE", tmp_path / "cache")
    run = tmp_path / "runs" / "m"
    run.mkdir(parents=True)
    (run / "preds_val.jsonl").write_text("".join(json.dumps(p) + "\n" for p in preds))
    return run


def test_a_prediction_without_a_mode_is_scored_in_its_cases_mode(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, [{"id": "c1", "command": "s/cat/dog/"}, {"id": "c2", "command": "dw"}])
    per, src = W.per_case_results("m", "val", CASES, rescore=True)
    assert src.startswith("re-scored") and per["c1"]["match"] and per["c2"]["match"]
    assert per["c2"]["mode"] == "keys"


def test_the_cache_answers_only_for_the_same_inputs(tmp_path, monkeypatch):
    run = _run(tmp_path, monkeypatch, [{"id": "c1", "command": "s/cat/cow/", "mode": "ex"}])
    per, _ = W.per_case_results("m", "val", CASES, rescore=True)
    assert not per["c1"]["match"]
    assert W.per_case_results("m", "val", CASES, rescore=True)[1] == "re-scored (cached)"
    assert not list((tmp_path / "cache").glob("*.partial"))
    # the prediction is corrected: scored again, not read from the cache
    (run / "preds_val.jsonl").write_text(json.dumps({"id": "c1", "command": "s/cat/dog/", "mode": "ex"}) + "\n")
    per, src = W.per_case_results("m", "val", CASES, rescore=True)
    assert src.startswith("re-scored 2") and per["c1"]["match"]
    # the expected buffer is corrected: scored again
    fixed = dict(CASES, c1=dict(CASES["c1"], buffer_after="dog\n\n"))
    per, src = W.per_case_results("m", "val", fixed, rescore=True)
    assert src.startswith("re-scored 2") and not per["c1"]["match"]
    # with re-scoring off, a stale cache is not an answer
    assert W.per_case_results("m", "val", dict(fixed, c1=dict(CASES["c1"], cursor=[1, 2])), rescore=False) == \
        ({}, "preds only (re-scoring disabled)")
