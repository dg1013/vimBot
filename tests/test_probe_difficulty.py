"""Tests for scripts/probe_difficulty.py's resume: which rows already in --out a probe may
count as done (those measured the way it measures, on the same version of their case), and a
row cut off in its write."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _probe_adapter(path, weights):
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text('{"r": 16}')
    (path / "adapter_model.safetensors").write_bytes(weights)
    return path


def _probe_args(**over):
    from types import SimpleNamespace
    return SimpleNamespace(**dict(dict(num_generations=8, temperature=1.0, max_completion_length=192, seed=42,
                                       timeout=5.0), **over))


REG = {"name": "a-model", "hf_id": "org/a-model", "revision": "abc"}
PROBE_CASES = [{"id": i, "instruction": "do %s" % i, "buffer_before": "x\n", "buffer_after": "y\n"} for i in "ab"]


def test_probe_reuses_a_row_only_if_it_was_measured_the_same_way(tmp_path):
    """A file of four samples from one adapter counted as done for eight samples from another:
    rows were skipped by case id alone."""
    probe = pytest.importorskip("probe_difficulty")
    first = _probe_adapter(tmp_path / "first", b"weights-1")
    mine = probe.probe_settings(REG, first, "bf16", _probe_args())
    rows = [dict(id=c["id"], k=1, G=8, probe=mine, case_key=probe.case_key(c)) for c in PROBE_CASES]
    assert probe.reuse_problem(rows, mine, PROBE_CASES) is None
    moved = _probe_adapter(tmp_path / "elsewhere", b"weights-1")              # the same files, another folder
    assert probe.probe_settings(REG, moved, "bf16", _probe_args())["key"] == mine["key"]
    for other, what in ((probe.probe_settings(REG, _probe_adapter(tmp_path / "second", b"weights-2"), "bf16",
                                              _probe_args(num_generations=4)), "G, adapter_sha256"),
                        (probe.probe_settings(REG, first, "nf4", _probe_args()), "base"),
                        (probe.probe_settings(REG, first, "bf16", _probe_args(seed=7, temperature=0.7)),
                         "seed, temperature")):
        assert other["key"] != mine["key"]
        assert probe.reuse_problem(rows, other, PROBE_CASES) == "2 row(s) were measured with other settings (%s)" % what
    unrecorded = [{"id": "a", "k": 1, "G": 4}] + rows[1:]
    assert probe.reuse_problem(unrecorded, mine, PROBE_CASES).startswith("1 row(s) carry no record")
    edited = [dict(PROBE_CASES[0], buffer_after="z\n"), PROBE_CASES[1]]
    assert probe.reuse_problem(rows, mine, edited) == "1 row(s) were measured on another version of their case (first: a)"
    assert probe.reuse_problem([], mine, PROBE_CASES) is None


def test_probe_refuses_a_file_it_cannot_vouch_for_and_leaves_it(tmp_path):
    probe = pytest.importorskip("probe_difficulty")
    adapter = _probe_adapter(tmp_path / "adapter", b"weights")
    cases = tmp_path / "cases.jsonl"
    _write(cases, PROBE_CASES)
    out = tmp_path / "probe.jsonl"
    _write(out, [{"id": "a", "k": 3, "G": 4, "adapter": "runs/another/best"}])
    before = out.read_bytes()
    p = subprocess.run([sys.executable, str(REPO / "scripts" / "probe_difficulty.py"), "--model", "qwen3.5-4b",
                        "--adapter", str(adapter), "--base-dtype", "bf16", "--cases", str(cases), "--out", str(out)],
                       capture_output=True, text=True, timeout=120)
    assert p.returncode != 0 and "carry no record of how they were measured" in p.stderr
    assert "probe into a new --out" in p.stderr and out.read_bytes() == before


def test_probe_sets_aside_a_row_cut_off_in_its_write_and_the_retry_leaves_one_readable_row(tmp_path):
    """The reader skipped the cut-off row, the writer appended after it, and the retry's row
    joined the fragment on one line that never parsed: that prompt stayed unprobed."""
    probe = pytest.importorskip("probe_difficulty")
    out = tmp_path / "probe.jsonl"
    whole = [json.dumps({"id": i, "k": 1, "G": 8}) for i in "ab"]
    out.write_text(whole[0] + "\n" + whole[1] + "\n" + json.dumps({"id": "c", "k": 2, "G": 8})[:12])
    assert probe.already_probed(out) == {"a", "b"}                          # the cut-off row is not read
    said = probe.repair_tail(out)
    assert said.startswith("set aside a row cut off in its write (12 bytes)")
    with out.open("a", encoding="utf-8") as fh:                             # what the probe's writer does next
        fh.write(json.dumps({"id": "c", "k": 5, "G": 8}) + "\n")
    lines = out.read_text().splitlines()
    assert [json.loads(l)["id"] for l in lines] == ["a", "b", "c"]          # every line reads, c once
    assert probe.already_probed(out) == {"a", "b", "c"} and probe.repair_tail(out) is None
    (aside,) = tmp_path.glob("probe.jsonl.cut-off-*")
    assert aside.read_text() == json.dumps({"id": "c", "k": 2, "G": 8})[:12]


def test_probe_keeps_a_whole_last_row_that_lost_its_newline_and_stops_on_damage_inside(tmp_path):
    probe = pytest.importorskip("probe_difficulty")
    out = tmp_path / "probe.jsonl"
    out.write_text(json.dumps({"id": "a"}) + "\n" + json.dumps({"id": "b"}))
    assert probe.repair_tail(out) == "the last row of %s had lost its newline: added" % out
    assert out.read_text().endswith("\n") and probe.already_probed(out) == {"a", "b"}
    out.write_text(json.dumps({"id": "a"}) + "\n" + '{"id": "b", "k"' + json.dumps({"id": "b"}) + "\n"
                   + json.dumps({"id": "c"}) + "\n")
    with pytest.raises(SystemExit, match="probe.jsonl:2 does not parse, and it is not the last line"):
        probe.already_probed(out)


def test_probe_repairs_before_its_writer_appends():
    src = (REPO / "scripts" / "probe_difficulty.py").read_text(encoding="utf-8")
    assert src.index("problem = reuse_problem(rows, settings, cases)") < src.index("repaired = repair_tail(args.out)")
    assert src.index("repaired = repair_tail(args.out)") < src.index('out_path.open("a", encoding="utf-8")')
    assert '"probe": settings, "case_key": case_key(case)' in src
    teacher = (REPO / "scripts" / "teacher27b" / "teacher27b.py").read_text(encoding="utf-8")
    assert teacher.index("repaired = repair_tail(out_path)") < teacher.index("done = already_probed(out_path)")
