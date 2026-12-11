"""The shipped split files, checked as data.

`tests/test_datagen.py` exercises the ALLOCATOR on a synthetic corpus, but
the files under `data/splits/` are frozen and are mutated afterwards by
`scripts/refresh_splits.py` — appends, refreshes and moves the allocator
never sees. Nothing checked those files until a leak got through: `--add-new`
guarded a new row's gold command against test alone, so eight quota-fill rows
joined train while six val rows already held their commands (found and
repaired 2026-09-06).

These tests are the standing check. They read the real files, so they fail on
a bad curation pass rather than on a bad allocator.

They compare on the ALLOCATOR's keys, not on raw strings. An earlier version
compared bytes, which is a weaker check than the invariant it asserts: two
buffers differing only by a final newline are one template to `norm_buffer`
and to `evaluate.py`, so the raw check passed while `1\n2\n3\n4\n5` sat in
test and `1\n2\n3\n4\n5\n` sat in train (2026-09-06). 2,419 of 7,512 rows
carry no final newline -- the mined corpora store none and the hand-authored
rows do -- so the gap runs along the seam where duplicate content is likeliest.
"""

import collections
import itertools
import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SPLITS = REPO / "data" / "splits"
NAMES = ("train", "val", "test")

sys.path.insert(0, str(REPO / "scripts"))

from refresh_splits import buffer_key, command_key   # noqa: E402
from generate_data import norm_instruction           # noqa: E402


def _rows(name):
    p = SPLITS / f"{name}.jsonl"
    if not p.exists():
        pytest.skip(f"{p} not present")
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


@pytest.fixture(scope="module")
def splits():
    return {n: _rows(n) for n in NAMES}


@pytest.fixture(scope="module")
def corpus():
    p = REPO / "data" / "combined_cases.jsonl"
    if not p.exists():
        pytest.skip("corpus not built")
    return {json.loads(l)["id"]: json.loads(l)
            for l in p.open(encoding="utf-8") if l.strip()}


def test_every_corpus_row_is_placed_exactly_once(splits, corpus):
    seen = collections.Counter(r["id"] for rows in splits.values() for r in rows)
    assert not [i for i, n in seen.items() if n > 1], "id in two splits or twice in one"
    assert set(seen) == set(corpus), (
        "unplaced: %s / not in corpus: %s"
        % (sorted(set(corpus) - set(seen))[:5], sorted(set(seen) - set(corpus))[:5]))


def test_split_rows_match_the_corpus(splits, corpus):
    stale = [r["id"] for rows in splits.values() for r in rows
             if any(r.get(f) != corpus[r["id"]].get(f)
                    for f in ("instruction", "gold_command", "buffer_before",
                              "buffer_after", "cursor", "mode"))]
    assert not stale, "split copy differs from the corpus: %s" % stale[:5]


@pytest.mark.parametrize("a, b", list(itertools.combinations(NAMES, 2)))
@pytest.mark.parametrize("key, label", [(buffer_key, "buffer template"),
                                        (command_key, "gold command")])
def test_no_field_spans_two_splits(splits, a, b, key, label):
    """Buffer templates are disjoint across splits, and a
    gold command stays inside one split (2026-09-06). Keyed the
    way the allocator keys them, so a trailing newline cannot hide a twin."""
    shared = {key(r) for r in splits[a]} & {key(r) for r in splits[b]}
    assert not shared, "%d %s(s) in both %s and %s, e.g. %r" % (
        len(shared), label, a, b, sorted(shared)[0])


def test_paraphrase_clusters_do_not_straddle_splits(splits):
    """Rows sharing (buffer, cursor, command) are paraphrases of one case;
    the split rules keep a cluster whole."""
    home = {}
    for name, rows in splits.items():
        for r in rows:
            home.setdefault(
                (buffer_key(r), tuple(r.get("cursor") or (1, 1)),
                 command_key(r)), set()).add(name)
    straddling = [k for k, v in home.items() if len(v) > 1]
    assert not straddling, "%d cluster(s) straddle splits" % len(straddling)


def test_instructions_are_unique_per_buffer(splits):
    """The dedup key: (normalized instruction, buffer_before)."""
    key = collections.Counter(
        (norm_instruction(r["instruction"]), buffer_key(r))
        for rows in splits.values() for r in rows)
    dup = [k for k, n in key.items() if n > 1]
    assert not dup, "%d duplicate (instruction, buffer) pair(s)" % len(dup)


# ------------------------------------------------ the tool that moves rows

def _write(dirpath, name, rows):
    (dirpath / f"{name}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _fixture_splits(tmp_path, leak=True):
    """train holds a row whose command val also holds — the 2026-09-06 leak.
    leak=False gives val's row its own command: a clean state to add to."""
    def row(i, buf, cmd):
        return {"id": i, "instruction": "do " + i, "buffer_before": buf,
                "gold_command": cmd, "buffer_after": "x", "cursor": [1, 1],
                "mode": "ex"}
    train = [row("t-1", "a\n", "%s/a/b/"), row("t-2", "b\n", "3,8d")]
    val = [row("v-1", "c\n", "3,8d" if leak else "4,9d"), row("v-2", "d\n", "%s/x/y/")]
    test = [row("e-1", "e\n", "1d")]
    for name, rows in (("train", train), ("val", val), ("test", test)):
        _write(tmp_path, name, rows)
    return {r["id"]: r for r in train + val + test}


def _move(tmp_path, ids, corpus, to):
    """move_rows on the files' state, in memory, the way main() calls it."""
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    from refresh_splits import load_splits, move_rows
    return move_rows(load_splits(tmp_path), ids, corpus, to)


def _main(monkeypatch, tmp_path, corpus_rows, *flags):
    """refresh_splits.main() over tmp_path, with corpus_rows as the corpus."""
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    import refresh_splits
    cases = tmp_path / "corpus.jsonl"
    cases.write_text("".join(json.dumps(r) + "\n" for r in corpus_rows), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["refresh_splits.py", "--cases", str(cases),
                                      "--splits", str(tmp_path), *flags])
    refresh_splits.main()


def _files(tmp_path):
    return {n: (tmp_path / f"{n}.jsonl").read_bytes() for n in NAMES}


def test_move_repairs_a_command_that_spans_two_splits(tmp_path):
    corpus = _fixture_splits(tmp_path)
    after = _move(tmp_path, ["v-1"], corpus, "train")
    val, train = after["val"], after["train"]
    assert [r["id"] for r in val] == ["v-2"]
    assert "v-1" in [r["id"] for r in train]
    assert not ({r["gold_command"] for r in train} & {r["gold_command"] for r in val})


def test_move_is_refused_when_it_would_create_a_leak(tmp_path):
    corpus = _fixture_splits(tmp_path)
    # t-2 carries 3,8d, which val's v-1 also carries: moving t-2 to test would
    # put that command in both val and test instead of repairing anything
    with pytest.raises(SystemExit) as e:
        _move(tmp_path, ["t-2"], corpus, "test")
    assert "gold command" in str(e.value)
    assert len([l for l in (tmp_path / "test.jsonl").open() if l.strip()]) == 1


def test_move_refuses_an_unknown_or_already_placed_id(tmp_path):
    corpus = _fixture_splits(tmp_path)
    with pytest.raises(SystemExit):
        _move(tmp_path, ["nope"], corpus, "train")
    with pytest.raises(SystemExit):
        _move(tmp_path, ["t-1"], corpus, "train")


def test_move_is_refused_when_only_the_normalized_keys_collide(tmp_path):
    """The 2026-09-06 hole: test held `1\n2\n3` and train `1\n2\n3\n`, which
    are one template to the allocator and two strings to a byte comparison.

    A clean fixture on purpose -- `_fixture_splits` carries a deliberate
    command leak, which would refuse the move for the wrong reason.
    """
    def row(i, buf, cmd):
        return {"id": i, "instruction": "do " + i, "buffer_before": buf,
                "gold_command": cmd, "buffer_after": "x", "cursor": [1, 1],
                "mode": "ex"}
    train = [row("t-1", "1\n2\n3\n", "1d")]          # with the final newline
    val = [row("v-1", "c\n", "2d")]
    test = [row("e-1", "1\n2\n3", "3d")]              # without it
    for name, rows in (("train", train), ("val", val), ("test", test)):
        _write(tmp_path, name, rows)
    corpus = {r["id"]: r for r in train + val + test}
    # the byte comparison the guard used until 2026-09-06 sees nothing here,
    # which is what makes this a regression test rather than a tautology
    assert not ({r["buffer_before"] for r in train}
                & {r["buffer_before"] for r in test})
    with pytest.raises(SystemExit) as e:
        _move(tmp_path, ["v-1"], corpus, "test")
    msg = str(e.value)
    assert "1 buffer(s) in both" in msg and "test" in msg and "train" in msg


def test_add_new_refuses_a_buffer_that_differs_only_by_a_trailing_newline(
        tmp_path, monkeypatch, capsys):
    """The append guard reads the same keys the move guard does."""
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    import refresh_splits

    _fixture_splits(tmp_path, leak=False)
    # test holds this template as "e\n"; the new row spells it without the
    # final newline, the way every mined corpus in this repo (repository) does
    unplaced = {"id": "n-1", "instruction": "brand new sentence",
                "buffer_before": "e", "gold_command": "9d",
                "buffer_after": "x", "cursor": [1, 1], "mode": "ex"}
    cases = tmp_path / "corpus.jsonl"
    rows = [json.loads(l) for name in NAMES
            for l in (tmp_path / f"{name}.jsonl").open() if l.strip()]
    cases.write_text("".join(json.dumps(r) + "\n" for r in rows + [unplaced]),
                     encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["refresh_splits.py", "--cases", str(cases),
                                      "--splits", str(tmp_path), "--add-new", "train"])
    refresh_splits.main()
    out = capsys.readouterr().out
    # different strings, one template: a raw comparison admits the row
    assert unplaced["buffer_before"] not in {r["buffer_before"] for r in rows}
    assert "refused n-1: buffer already in test" in out
    train = [json.loads(l) for l in (tmp_path / "train.jsonl").open() if l.strip()]
    assert "n-1" not in [r["id"] for r in train]


def test_add_new_keys_a_command_by_mode(tmp_path, monkeypatch, capsys):
    """keys `dd` and ex `dd` are different commands; the allocator keys them
    apart, so the guard must not refuse one for the other."""
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    import refresh_splits

    _fixture_splits(tmp_path, leak=False)
    test = [json.loads(l) for l in (tmp_path / "test.jsonl").open() if l.strip()]
    test[0]["gold_command"] = "dd"
    test[0]["mode"] = "ex"
    _write(tmp_path, "test", test)
    unplaced = {"id": "n-2", "instruction": "an unrelated sentence",
                "buffer_before": "z\ny\n", "gold_command": "dd",
                "buffer_after": "x", "cursor": [1, 1], "mode": "keys"}
    cases = tmp_path / "corpus.jsonl"
    rows = [json.loads(l) for name in NAMES
            for l in (tmp_path / f"{name}.jsonl").open() if l.strip()]
    cases.write_text("".join(json.dumps(r) + "\n" for r in rows + [unplaced]),
                     encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["refresh_splits.py", "--cases", str(cases),
                                      "--splits", str(tmp_path), "--add-new", "train"])
    refresh_splits.main()
    assert "wrote train.jsonl" in capsys.readouterr().out
    train = [json.loads(l) for l in (tmp_path / "train.jsonl").open() if l.strip()]
    assert "n-2" in [r["id"] for r in train]


# ------------------------- the curation tool answers to the same invariant

def _curation_fixture():
    """index and home as apply_curation sees them: a train row and a test row
    holding one template in the two spellings the corpora use."""
    train = {"id": "t-1", "instruction": "delete the second line",
             "buffer_before": "1\n2\n3\n", "gold_command": "2d",
             "buffer_after": "1\n3\n", "cursor": [1, 1], "mode": "ex"}
    test = {"id": "e-1", "instruction": "blank every digit",
            "buffer_before": "1\n2\n3", "gold_command": "%s/\\d/0/g",
            "buffer_after": "0\n0\n0", "cursor": [1, 1], "mode": "ex"}
    other = {"id": "t-2", "instruction": "delete the last line",
             "buffer_before": "a\nb\n", "gold_command": "$d",
             "buffer_after": "a\n", "cursor": [1, 1], "mode": "ex"}
    index = {r["id"]: ("v3", "handcrafted_cases.jsonl", r)
             for r in (train, test, other)}
    home = {"t-1": "train", "e-1": "test", "t-2": "train"}
    return train, test, other, index, home


def test_curation_refuses_an_edit_that_crosses_a_split():
    """Giving a train row a test row's buffer was accepted until 2026-09-06."""
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    from apply_curation import crosses_a_split
    train, test, _other, index, home = _curation_fixture()
    edited = dict(train, buffer_before=test["buffer_before"])
    why = crosses_a_split(edited, index, home)
    assert why and "buffer template" in why and "e-1" in why


def test_curation_sees_through_the_trailing_newline():
    """The two spellings are one template, so the raw comparison is not enough:
    train's `1\n2\n3\n` already collides with test's `1\n2\n3`."""
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    from apply_curation import crosses_a_split
    train, test, _other, index, home = _curation_fixture()
    assert train["buffer_before"] != test["buffer_before"]      # not raw-equal
    why = crosses_a_split(train, index, home)
    assert why and "buffer template" in why


def test_curation_refuses_a_command_or_instruction_that_crosses_a_split():
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    from apply_curation import crosses_a_split
    train, test, _other, index, home = _curation_fixture()
    train = dict(train, buffer_before="z\n")                   # clear the buffer clash
    index["t-1"] = ("v3", "handcrafted_cases.jsonl", train)
    assert "gold command" in crosses_a_split(
        dict(train, gold_command=test["gold_command"]), index, home)
    assert "instruction" in crosses_a_split(
        dict(train, instruction="  Blank   Every Digit  "), index, home)


def test_curation_allows_a_collision_inside_one_split():
    """A command may be shared with the split the row is already in -- that is
    what keeps a command inside one split, not what violates it."""
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    from apply_curation import crosses_a_split
    train, _test, other, index, home = _curation_fixture()
    train = dict(train, buffer_before="z\n")
    index["t-1"] = ("v3", "handcrafted_cases.jsonl", train)
    assert crosses_a_split(dict(train, gold_command=other["gold_command"]),
                           index, home) is None


def test_curation_skips_the_check_for_an_unplaced_row():
    """A row in no split is guarded by --add-new when it is placed."""
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    from apply_curation import crosses_a_split
    train, test, _other, index, home = _curation_fixture()
    del home["t-1"]
    assert crosses_a_split(dict(train, buffer_before=test["buffer_before"]),
                           index, home) is None


def test_curation_and_the_allocator_share_one_definition():
    """Three copies of `norm_buffer` is how the split leak survived review."""
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    import apply_curation
    from generate_data import norm_buffer, norm_instruction
    assert apply_curation.norm("a\nb\n") == norm_buffer("a\nb\n")
    assert apply_curation.norm("a\nb") == apply_curation.norm("a\nb\n")
    assert apply_curation.norm(None) is None
    assert apply_curation.norm_ins is norm_instruction


def test_move_dry_run_writes_nothing(tmp_path, monkeypatch):
    corpus = _fixture_splits(tmp_path)
    before = _files(tmp_path)
    _main(monkeypatch, tmp_path, corpus.values(), "--dry-run", "--move", "v-1", "--to", "train")
    assert _files(tmp_path) == before


# ---------------- the whole proposed state is checked before any file changes

def test_a_refused_move_writes_nothing_even_where_the_refresh_would(tmp_path, monkeypatch):
    """The refresh used to write each split before the move was checked: an
    unknown id left train emptied (its rows were not in this corpus)."""
    corpus = _fixture_splits(tmp_path, leak=False)
    before = _files(tmp_path)
    without_train = [r for r in corpus.values() if not r["id"].startswith("t-")]
    with pytest.raises(SystemExit, match="not in any split"):
        _main(monkeypatch, tmp_path, without_train, "--move", "nope", "--to", "test")
    assert _files(tmp_path) == before


def test_a_new_row_sharing_a_test_template_is_refused(tmp_path, monkeypatch):
    corpus = _fixture_splits(tmp_path, leak=False)
    test = [dict(corpus["e-1"], template_id="tpl-7")]
    _write(tmp_path, "test", test)
    corpus["e-1"] = test[0]
    before = _files(tmp_path)
    new = {"id": "n-3", "instruction": "something else entirely", "buffer_before": "q\nr\n",
           "gold_command": "2,3d", "buffer_after": "q\n", "cursor": [1, 1], "mode": "ex",
           "template_id": "tpl-7"}
    with pytest.raises(SystemExit, match="template key straddles"):
        _main(monkeypatch, tmp_path, list(corpus.values()) + [new], "--add-new", "train")
    assert _files(tmp_path) == before


def test_an_edit_that_puts_a_buffer_on_both_sides_is_refused(tmp_path, monkeypatch):
    corpus = _fixture_splits(tmp_path, leak=False)
    before = _files(tmp_path)
    edited = dict(corpus, **{"t-1": dict(corpus["t-1"], buffer_before=corpus["e-1"]["buffer_before"])})
    with pytest.raises(SystemExit, match="buffer key straddles"):
        _main(monkeypatch, tmp_path, edited.values())
    assert _files(tmp_path) == before


def test_the_frozen_splits_pass_the_allocators_own_check(splits):
    sys.path.insert(0, str(REPO / "scripts"))
    import refresh_splits
    assert refresh_splits.leaks(splits) == []


# ---------------- what a refresh will not do unless told to (2026-11-30)

def test_an_empty_corpus_does_not_empty_the_splits(tmp_path, monkeypatch):
    """A corpus file left empty by a failed build read as "every row was deleted"."""
    _fixture_splits(tmp_path, leak=False)
    before = _files(tmp_path)
    with pytest.raises(SystemExit, match="holds no rows"):
        _main(monkeypatch, tmp_path, [])
    assert _files(tmp_path) == before
    _main(monkeypatch, tmp_path, [], "--allow-empty")
    assert set(_files(tmp_path).values()) == {b""}


def test_a_large_drop_has_to_be_asked_for(tmp_path, monkeypatch):
    corpus = _fixture_splits(tmp_path, leak=False)
    before = _files(tmp_path)
    left = [r for r in corpus.values() if r["id"] in ("t-1", "e-1")]
    with pytest.raises(SystemExit, match="Raise --max-drop to 3"):
        _main(monkeypatch, tmp_path, left, "--max-drop", "2")
    assert _files(tmp_path) == before
    _main(monkeypatch, tmp_path, left, "--max-drop", "3")
    assert [len(v.splitlines()) for v in _files(tmp_path).values()] == [1, 0, 1]


def test_a_field_the_corpus_dropped_leaves_the_split_row_too(tmp_path, monkeypatch):
    """The split row used to be overlaid with the corpus row, so a field deleted
    from the corpus stayed in the split file for good."""
    corpus = _fixture_splits(tmp_path, leak=False)
    stale = dict(corpus["e-1"], keys_raw="1dd", needs_review=True)
    _write(tmp_path, "test", [stale])
    untouched = (tmp_path / "train.jsonl").read_bytes()
    _main(monkeypatch, tmp_path, corpus.values())
    row = json.loads((tmp_path / "test.jsonl").read_text())
    assert "keys_raw" not in row and row["needs_review"] is True
    assert list(row)[:len(corpus["e-1"])] == list(corpus["e-1"])        # the row's own key order
    assert (tmp_path / "train.jsonl").read_bytes() == untouched         # an unchanged file, byte for byte


def _fifteen(tmp_path):
    """One category, fifteen unrelated cases: large enough for the coverage rule."""
    rows = [{"id": "c-%02d" % i, "category": "substitute", "source": "handcrafted", "mode": "ex",
             "instruction": "Replace word%d with thing%d everywhere" % (i, i),
             "buffer_before": "word%d here\nand word%d there\n" % (i, i),
             "gold_command": "%%s/word%d/thing%d/g" % (i, i),
             "buffer_after": "thing%d here\nand thing%d there\n" % (i, i)} for i in range(15)]
    for name, part in (("train", rows[:13]), ("val", rows[13:14]), ("test", rows[14:])):
        _write(tmp_path, name, part)
    return rows


def test_a_move_that_empties_a_group_out_of_a_split_is_refused(tmp_path, monkeypatch):
    """Leakage was checked on the proposed state and coverage was not: moving the
    last validation row of a category into train went through."""
    rows = _fifteen(tmp_path)
    before = _files(tmp_path)
    with pytest.raises(SystemExit, match="leave a group out of a split"):
        _main(monkeypatch, tmp_path, rows, "--move", "c-13", "--to", "train")
    assert _files(tmp_path) == before
    _main(monkeypatch, tmp_path, rows)                                  # the state as it stands is fine


# ---------------- the three files are published as one set

def _killed_after_the_first_move(monkeypatch):
    import fileset
    real, moves = os.replace, []

    def replace(src, dst):
        if str(dst).endswith(".jsonl"):
            moves.append(dst)
            if len(moves) == 2:
                raise KeyboardInterrupt("killed between two moves")
        return real(src, dst)
    monkeypatch.setattr(fileset.os, "replace", replace)
    return real


def test_an_interrupted_publication_is_finished_by_the_next_run(tmp_path, monkeypatch, capsys):
    """Three moves are three steps: a run killed after the first left the moved row
    in train and still in val."""
    import fileset
    corpus = _fixture_splits(tmp_path, leak=True)
    real = _killed_after_the_first_move(monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        _main(monkeypatch, tmp_path, corpus.values(), "--move", "v-1", "--to", "train")
    assert fileset.pending(tmp_path)
    monkeypatch.setattr(fileset.os, "replace", real)
    with pytest.raises(SystemExit, match="unfinished publication"):     # a dry run reads, so it must not go on
        _main(monkeypatch, tmp_path, corpus.values(), "--dry-run")
    _main(monkeypatch, tmp_path, corpus.values())
    assert "finished an interrupted publication" in capsys.readouterr().out
    where = [n for n in NAMES for l in (tmp_path / f"{n}.jsonl").read_text().splitlines() if json.loads(l)["id"] == "v-1"]
    assert where == ["train"] and not fileset.pending(tmp_path) and not list(tmp_path.glob("*.partial"))


def test_a_second_writer_stops_and_the_replaced_files_are_kept(tmp_path, monkeypatch):
    import fileset
    corpus = _fixture_splits(tmp_path, leak=True)
    before = _files(tmp_path)
    with fileset.locked(tmp_path):
        with pytest.raises(SystemExit, match="another run is writing"):
            _main(monkeypatch, tmp_path, corpus.values(), "--move", "v-1", "--to", "train")
    assert _files(tmp_path) == before
    _main(monkeypatch, tmp_path, corpus.values(), "--move", "v-1", "--to", "train")
    assert {n: (tmp_path / ".previous" / f"{n}.jsonl").read_bytes() for n in NAMES} == before


def test_a_publication_that_cannot_be_finished_says_so(tmp_path):
    import fileset
    (tmp_path / "a.jsonl").write_text("old\n")
    fileset.publish(tmp_path, {"a.jsonl": "new\n"})
    assert (tmp_path / "a.jsonl").read_text() == "new\n" and (tmp_path / ".previous" / "a.jsonl").read_text() == "old\n"
    (tmp_path / "b.jsonl.partial").write_text("never published\n")
    assert "removed 1 staged file" in fileset.recover(tmp_path) and fileset.recover(tmp_path) is None
    (tmp_path / ".publish.json").write_text(json.dumps({"files": {"a.jsonl": "0" * 64}}))
    with pytest.raises(SystemExit, match="neither the file that was being replaced nor its replacement"):
        fileset.recover(tmp_path)


# ---------------- the builder publishes only a proposal that passed

def _build(monkeypatch, tmp_path, rows, *flags):
    import build_splits
    cases = tmp_path / "corpus.jsonl"
    cases.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["build_splits.py", "--cases", str(cases), "--outdir", str(tmp_path), *flags])
    build_splits.main()


def test_the_builder_does_not_replace_split_files_unasked(tmp_path, monkeypatch):
    """Its default folder is the frozen one, and a rebuild deals every row again."""
    rows = _fifteen(tmp_path)
    before = _files(tmp_path)
    with pytest.raises(SystemExit, match="already holds split files"):
        _build(monkeypatch, tmp_path, rows, "--smoke")
    assert _files(tmp_path) == before
    _build(monkeypatch, tmp_path, rows, "--smoke", "--overwrite")
    assert sum(len(v.splitlines()) for v in _files(tmp_path).values()) == 15
    assert (tmp_path / "report.md").exists() and (tmp_path / ".previous" / "train.jsonl").read_bytes() == before["train"]


def test_two_builders_that_both_found_the_folder_empty_do_not_both_publish(tmp_path, monkeypatch):
    """The empty-folder check ran before the lock was taken: two builds could both find the
    folder empty, and the second then replaced the first one's files without --overwrite."""
    import build_splits
    (tmp_path / "corpus").mkdir()
    rows = _fifteen(tmp_path / "corpus")
    out = tmp_path / "splits"
    real_allocate, first = build_splits.allocate, []

    def allocate(*a, **kw):
        if not first:                       # the second builder has looked; the first now runs whole
            first.append(True)
            _build(monkeypatch, tmp_path / "corpus", rows, "--smoke", "--outdir", str(out))
        return real_allocate(*a, **kw)

    monkeypatch.setattr(build_splits, "allocate", allocate)
    with pytest.raises(SystemExit, match="already holds split files"):
        _build(monkeypatch, tmp_path / "corpus", rows, "--smoke", "--outdir", str(out))
    assert first and _files(out)
    assert not list((out / ".previous").glob("*.jsonl"))          # nothing was replaced: one publication


def test_a_proposal_that_fails_coverage_leaves_the_split_files_alone(tmp_path, monkeypatch, capsys):
    """The files were truncated and rewritten before the coverage verdict, so a
    refused proposal had already replaced them."""
    rows = _fifteen(tmp_path)
    before = _files(tmp_path)
    with pytest.raises(SystemExit, match="the split files are untouched"):
        _build(monkeypatch, tmp_path, rows, "--overwrite", "--test-min", "0", "--test-max", "0")
    assert "COVERAGE:" in capsys.readouterr().err
    assert _files(tmp_path) == before
    assert (tmp_path / "rejected" / "report.md").exists() and (tmp_path / "rejected" / "train.jsonl").exists()


def test_nothing_reads_the_splits_while_a_publication_is_unfinished(tmp_path, monkeypatch):
    """The tools that write the set finish a cut-off publication before they read. Every
    other reader goes through evaluate.load_jsonl, which has to stop until they have."""
    import evaluate
    import fileset
    assert evaluate.UNFINISHED_SET == fileset.JOURNAL
    corpus = _fixture_splits(tmp_path, leak=True)
    real = _killed_after_the_first_move(monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        _main(monkeypatch, tmp_path, corpus.values(), "--move", "v-1", "--to", "train")
    monkeypatch.setattr(fileset.os, "replace", real)
    both = [n for n in NAMES for l in (tmp_path / f"{n}.jsonl").read_text().splitlines() if json.loads(l)["id"] == "v-1"]
    assert both == ["train", "val"]                                     # what a reader would have loaded
    for name in NAMES:
        with pytest.raises(SystemExit, match="part-way through being replaced"):
            evaluate.load_jsonl(str(tmp_path / f"{name}.jsonl"))
    _main(monkeypatch, tmp_path, corpus.values())
    assert sum(len(evaluate.load_jsonl(str(tmp_path / f"{n}.jsonl"))) for n in NAMES) == len(corpus)


def test_the_step_back_is_one_whole_set_or_none(tmp_path, monkeypatch):
    """The files being replaced were copied into .previous/ one by one, over the copies
    from the publication before. A run killed between two copies left a step back made
    of two versions, which is the folder a failed publication tells you to restore from."""
    import fileset
    for v in ("one", "two"):
        fileset.publish(tmp_path, {"a.jsonl": v + "\n", "b.jsonl": v + "\n"})
    assert {p.name: p.read_text() for p in (tmp_path / ".previous").iterdir()} == {"a.jsonl": "one\n", "b.jsonl": "one\n"}
    real, copied = fileset.shutil.copy2, []

    def copy2(src, dst):
        copied.append(src)
        if len(copied) == 2:
            raise KeyboardInterrupt("killed between two copies")
        return real(src, dst)
    monkeypatch.setattr(fileset.shutil, "copy2", copy2)
    with pytest.raises(KeyboardInterrupt):
        fileset.publish(tmp_path, {"a.jsonl": "three\n", "b.jsonl": "three\n"})
    monkeypatch.setattr(fileset.shutil, "copy2", real)
    assert {p.name: p.read_text() for p in (tmp_path / ".previous").iterdir()} == {"a.jsonl": "one\n", "b.jsonl": "one\n"}
    assert (tmp_path / "a.jsonl").read_text() == (tmp_path / "b.jsonl").read_text() == "two\n"
    assert not fileset.pending(tmp_path)                                # nothing was moved: there is nothing to finish
    assert "removed 2 staged file" in fileset.recover(tmp_path)
    fileset.publish(tmp_path, {"a.jsonl": "three\n", "b.jsonl": "three\n"})
    assert {p.name: p.read_text() for p in (tmp_path / ".previous").iterdir()} == {"a.jsonl": "two\n", "b.jsonl": "two\n"}
    assert not (tmp_path / ".previous.new").exists()
