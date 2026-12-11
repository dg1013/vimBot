"""Validate/ingest pipeline for vimBot synthetic data.

Generation is split in two (2026-08-11): candidate tuples are
authored by a frontier teacher (Claude, in-session) into JSONL (JSON Lines) files under
data/candidates/; this script is the deterministic half — it validates every
candidate through the sandboxed executor and keeps only tuples whose command
actually reproduces the claimed buffer AND changes the buffer.

Candidate schema (one scenario per line, 1-3 instruction paraphrases):
    category       str    taxonomy category
    tier           "T1" | "T2" | "T3"
    mode           "ex" | "keys"
    buffer_before  str
    cursor         [line, col]   optional: left out or null is [1, 1]; a place in
                                 buffer_before, its column in bytes as vim counts them
    command        str    the gold command
    buffer_after   str    the buffer the teacher claims the command produces
    instructions   [str]  natural-language paraphrases (each becomes a case)
    domain         str    optional buffer-content domain tag

Validation stages, each a reject_reason in data/quarantine.jsonl:
    parse              missing/ill-typed fields, multi-line command, a cursor
                       that is not a place in buffer_before
    excluded_scope     frozen-scope screen (save/quit, macros, registers,
                       visual, multi-file, :normal, shell). Best-effort
                       static screens; the execution comparison below is the
                       real gate — anything that slips through and still
                       matches the claimed buffer did not save/quit/etc. in
                       any way that matters to the buffer contract.
    bad_keys_notation  a <...> token translate_keys does not support
    invalid            vim error or timeout
    mismatch           executed buffer != claimed buffer_after
    noop               buffer unchanged (reward-hacking guard)
    dup                exact (instruction, buffer) or near-dup
                       (instruction-token-hash, command) already kept

Keepers append to data/generated_cases.jsonl in the dataset schema plus additive
fields: tier, template_id, paraphrase_group, domain, teacher. buffer_after is
the executed buffer exactly as vim wrote it; normalization applies only when
buffers are compared. Rejects keep the executed buffer (buffer_executed) —
preference-pair negatives for a later round. All of one candidate's rows go out in a
single write, so an interrupted run never keeps part of a candidate.

Resumable: on start the script rebuilds per-cell id counters, the dedup
index, and the ids of the candidates already kept or quarantined, so
re-running with the same candidate files is a no-op. A candidate's id covers
everything that decides its outcome (the target and cursor included), so a
corrected candidate is processed afresh; --retry-quarantined retries earlier
rejects under their own ids too.

Usage:
    python scripts/generate_data.py --candidates data/candidates/*.jsonl
"""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import cursor_cols  # noqa: E402
from executor import _KEYMAP, run_vim  # noqa: E402
from settings import load_settings  # noqa: E402
from scope import ex_fragments_from_keys, screen_dangerous  # noqa: E402

# The defaults, from configs/settings.toml at import. main() passes the
# --settings file's own section on, so a custom file governs validation and
# the recorded teacher alike.
_GEN = load_settings()["generate"]

TEACHER = _GEN["teacher"]


# ---------------------------------------------------------------- normalizing

def norm_buffer(text: str) -> tuple[str, ...]:
    """Line-list form ignoring one trailing newline (matches evaluate.py)."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return tuple(lines)


def norm_instruction(text: str) -> str:
    return " ".join(text.lower().split())


def instruction_token_hash(text: str) -> str:
    """Near-dup hash: order-insensitive normalized-token digest."""
    tokens = sorted(set(re.findall(r"[a-z0-9]+", text.lower())))
    return hashlib.sha1(" ".join(tokens).encode()).hexdigest()[:16]


def _well_formed(cand) -> bool:
    """A record whose id can be built from its fields."""
    ins = cand.get("instructions") if isinstance(cand, dict) else None
    return isinstance(ins, list) and all(isinstance(i, str) for i in ins)


def cursor_of(cand: dict):
    """The candidate's cursor, [1, 1] when it states none: the field left out, or null.
    Hashing, validation and execution all read it here, so they cannot disagree."""
    cursor = cand.get("cursor")
    return [1, 1] if cursor is None else cursor


def candidate_id(cand: dict) -> str:
    """Stable content id used for resumability: everything that decides the
    outcome, the cursor and the claimed buffer included, so a corrected
    candidate is a new one. A record that is not well formed gets an id from
    its raw content and reaches the parse check like any other reject."""
    if not _well_formed(cand):
        raw = json.dumps(cand, ensure_ascii=False, sort_keys=True)
        return "raw-" + hashlib.sha1(raw.encode()).hexdigest()[:12]
    payload = json.dumps(
        [
            cand.get("category"), cand.get("tier"), cand.get("mode"),
            cand.get("buffer_before"), cursor_of(cand),
            cand.get("command"), cand.get("buffer_after"),
            sorted(cand["instructions"]),
        ],
        ensure_ascii=False,
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def legacy_candidate_id(cand: dict) -> str | None:
    """The id before 2026-11-30, without the cursor and the claimed buffer.
    Rows kept until then name their source by it, so it still marks those
    candidates as done."""
    if not _well_formed(cand):
        return None
    payload = json.dumps(
        [
            cand.get("category"), cand.get("tier"), cand.get("mode"),
            cand.get("buffer_before"), cand.get("command"),
            sorted(cand["instructions"]),
        ],
        ensure_ascii=False,
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def id_of(cand: dict) -> str:
    """The candidate's own `candidate_id` when it states one, else its content id."""
    explicit = cand.get("candidate_id")
    return explicit if isinstance(explicit, str) and explicit else candidate_id(cand)


CANDIDATE_FIELDS = ("category", "tier", "mode", "buffer_before", "cursor",
                    "command", "buffer_after", "instructions", "domain")


# ---------------------------------------------------------- scope screens (ex)

# Ex command names that violate the frozen v1 scope. Matched against
# the command word after stripping ranges; abbreviations included.
_EX_FORBIDDEN = {
    # save / quit / persistence
    "w", "wr", "wri", "writ", "write", "wa", "wall", "wq", "wqa", "wqall",
    "x", "xit", "xa", "xall", "q", "qu", "qui", "quit", "qa", "qall",
    "exi", "exit", "up", "upd", "upda", "updat", "update", "sav", "saveas",
    # other files / buffers / windows / tabs
    "e", "ed", "edi", "edit", "ene", "enew", "fin", "find", "vi", "visual",
    "view", "n", "ne", "nex", "next", "prev", "previous", "fir", "first",
    "la", "last", "rew", "rewind", "b", "bu", "buf", "buffer", "bn", "bnext",
    "bp", "bprev", "bprevious", "bd", "bdelete", "ls", "buffers", "files",
    "ar", "arg", "args", "arga", "argadd", "argd", "argdelete",
    "sp", "split", "vs", "vsp", "vsplit", "new", "vnew",
    "tabe", "tabedit", "tabnew", "tabc", "tabclose",
    "r", "re", "rea", "read", "cd", "chd", "chdir", "lcd", "tcd",
    # scripting / :normal / shell
    "norm", "normal", "cal", "call", "exe", "exec", "execu", "execut",
    "execute", "so", "source", "ru", "runtime", "sh", "shell", "ter",
    "terminal", "mks", "mksession", "mkv", "mkview", "wv", "wviminfo",
    "rv", "rviminfo", "let", "unlet", "function", "while", "for", "if",
    "py", "python", "py3", "python3", "lua", "perl", "ruby",
}

# Addresses: line specs PLUS /pattern/ and ?pattern? search addresses
# (e.g. `.,/^=======/d` inside a :g — standard ex grammar).
_EX_RANGE = r"(?:[\s%$.,;+\-0-9']|/(?:[^/\\]|\\.)*/|\?(?:[^?\\]|\\.)*\?)*"
_EX_HEAD = re.compile(rf"^{_EX_RANGE}([a-zA-Z]+|[<>]+|[&~=#*@!])(!?)\s*(.*)$",
                      re.DOTALL)


def _screen_ex_segment(segment: str) -> str | None:
    """Return a violation description for one bar-separated ex segment."""
    segment = segment.strip()
    if not segment:
        return None
    m = _EX_HEAD.match(segment)
    if not m:
        return f"unparseable ex command: {segment!r}"
    word, _bang, rest = m.group(1), m.group(2), m.group(3)
    if word in ("!", "@", "*"):
        return f"forbidden ex command {word!r}"
    if word.isalpha() and word in _EX_FORBIDDEN:
        return f"forbidden ex command {word!r}"
    if word in ("g", "gl", "glo", "glob", "globa", "global",
                "v", "vg", "vgl", "vglo", "vglob", "vgloba", "vglobal"):
        # :g/pat/cmd — screen the trailing command recursively
        if not rest:
            return None
        delim = rest[0]
        i, n = 1, len(rest)
        while i < n:
            if rest[i] == "\\":
                i += 2
                continue
            if rest[i] == delim:
                break
            i += 1
        sub = rest[i + 1:] if i < n else ""
        if sub.strip():
            return _screen_ex_segment(sub)
    return None


def screen_ex(command: str) -> str | None:
    """Return a violation description, or None if the ex command is in scope.

    Two layers: the shared security screen in src/scope.py (damage-capable
    commands, enforced by run_vim too), then this module's broader taxonomy
    policy (macros, scripting, quit, ... — out of scope but not dangerous).
    """
    why = screen_dangerous(command, "ex")
    if why:
        return why
    cmd = command.strip()
    if cmd.startswith(":"):
        cmd = cmd[1:]
    # split on unescaped bars: each side is its own command in vim
    segments = re.split(r"(?<!\\)\|", cmd)
    for seg in segments:
        why = _screen_ex_segment(seg)
        if why:
            return why
    return None


# -------------------------------------------------------- scope screens (keys)

# 2026-08-18: visual mode, visual block, named registers and macro RECORDING
# were removed from this list. They are covered scope now: the
# scope rules of that day replaced the frozen-scope-v1 exclusion list.
# What remains is what is still out of scope, for reasons that are not
# taxonomy: macro playback executes register contents that may have come from
# the buffer rather than from the command, and ZZ/ZQ/Q/gQ save or open ex mode.
_KEYS_SCREENS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"@"), "macro playback (@)"),
    (re.compile(r"ZZ|ZQ"), "save/quit (ZZ/ZQ)"),
    (re.compile(r"^Q|^gQ"), "ex mode (Q/gQ)"),
]


def screen_keys(command: str) -> str | None:
    """Best-effort frozen-scope screen for a keys-mode command.

    Static screening cannot see mode context (a 'q' inside typed insert text
    is fine), so screens target normal-mode positions: start of command plus
    a few unambiguous substrings. Anything that slips through must still
    reproduce the claimed buffer to be kept.

    Ex fragments are screened via scope.ex_fragments_from_keys, which finds
    EVERY ':'...<CR> span rather than only a leading one. The old version
    checked just the first fragment of a command starting with ':', so
    'dd:set write<CR>:w! /path<CR>' passed unscreened.
    """
    why = screen_dangerous(command, "keys")
    if why:
        return why
    for pat, why in _KEYS_SCREENS:
        if pat.search(command):
            return why
    for frag in ex_fragments_from_keys(command):
        why = screen_ex(frag)
        if why:
            return why
    return None


_TOKEN = re.compile(r"<[^<>]*>")
_CTRL = re.compile(r"^<c-.>$")
_NAMED = {k for k in _KEYMAP}


def screen_keys_notation(command: str) -> str | None:
    """Every <...> token must be one translate_keys supports."""
    for tok in _TOKEN.findall(command):
        low = tok.lower()
        if low in _NAMED or _CTRL.match(low):
            continue
        return f"unsupported key token {tok!r}"
    return None


# ------------------------------------------------------------------- pipeline

REQUIRED_FIELDS = {
    "category": str, "tier": str, "mode": str, "buffer_before": str,
    "command": str, "buffer_after": str, "instructions": list,
}

def parse_candidate(cand: dict, categories: dict, gen: dict | None = None) -> str | None:
    """Return a parse-violation description, or None. `gen` is the settings
    file's [generate] section (default: configs/settings.toml's)."""
    gen = gen or _GEN
    for field, typ in REQUIRED_FIELDS.items():
        if field not in cand:
            return f"missing field {field!r}"
        if not isinstance(cand[field], typ):
            return f"field {field!r} is not {typ.__name__}"
    if cand["category"] not in categories:
        return f"unknown category {cand['category']!r}"
    if cand["tier"] not in ("T1", "T2", "T3"):
        return f"bad tier {cand['tier']!r}"
    if cand["mode"] not in ("ex", "keys"):
        return f"bad mode {cand['mode']!r}"
    if "\n" in cand["command"]:
        return "multi-line command"
    if not cand["command"].strip():
        return "empty command"
    if len(cand["command"]) > gen["max_command_len"]:
        return "command too long"
    if not cand["buffer_before"].strip("\n"):
        return "empty buffer_before"
    if len(cand["buffer_before"].split("\n")) > gen["max_buffer_lines"]:
        return "buffer_before too long"
    if not cand["instructions"] or not all(
            isinstance(i, str) and i.strip() for i in cand["instructions"]
    ):
        return "instructions must be a non-empty list of non-empty strings"
    cursor = cursor_of(cand)
    if (
            not isinstance(cursor, list) or len(cursor) != 2
            or not all(isinstance(c, int) and not isinstance(c, bool) and c >= 1 for c in cursor)
    ):
        return f"bad cursor {cursor!r}"
    # vim moves a cursor that is not in the buffer (past the last line, past a line's end,
    # inside a character), so the case would run from somewhere other than the place its
    # prompt states. The same rule as the hand-authored gates.
    return cursor_cols.problem(list(norm_buffer(cand["buffer_before"])) or [""], cursor)


class Corpus:
    """Kept-case index: dedup keys, per-cell counters, processed candidates."""

    def __init__(self) -> None:
        self.exact: set[tuple[str, tuple[str, ...]]] = set()
        self.near: set[tuple[str, str]] = set()
        self.next_seq: dict[tuple[str, str], int] = defaultdict(lambda: 1)
        self.kept_per_cell: dict[tuple[str, str], int] = defaultdict(int)
        self.kept: set[str] = set()        # candidates with cases in the output
        self.rejected: set[str] = set()    # candidates in the quarantine
        self.stale = 0                     # parse rejects the current rules accept

    @property
    def processed(self) -> set[str]:
        return self.kept | self.rejected

    def done(self, cand: dict, cid: str, retry_quarantined: bool = False) -> bool:
        """Already ingested: kept under its id, or under the id kept rows were
        named by before 2026-11-30; or rejected under its id, unless earlier
        rejects are being retried."""
        if cid in self.kept:
            return True
        if not cand.get("candidate_id") and legacy_candidate_id(cand) in self.kept:
            return True
        return cid in self.rejected and not retry_quarantined

    def load_existing(self, out_path: Path, quarantine_path: Path,
                      categories: dict | None = None, gen: dict | None = None) -> None:
        """Index the kept cases and the rejects. Given the taxonomy, a parse reject that the
        current rules accept is not held against its candidate: it was refused by a rule
        that has changed, and is tried again."""
        for row in iter_jsonl(out_path):
            self.register_case(row)
            if "source_candidate" in row:
                self.kept.add(row["source_candidate"])
            tid = row.get("template_id", "")
            m = re.match(r"^(.+)-(T\d)-(\d+)$", tid)
            if m:
                cell = (m.group(1), m.group(2))
                seq = int(m.group(3))
                self.next_seq[cell] = max(self.next_seq[cell], seq + 1)
        for row in iter_jsonl(quarantine_path):
            fields = {k: row.get(k) for k in CANDIDATE_FIELDS}
            if (categories is not None and row.get("reject_reason") == "parse"
                    and parse_candidate(fields, categories, gen) is None):
                self.stale += 1
                continue
            if "candidate_id" in row:
                self.rejected.add(row["candidate_id"])
            # a reject keeps the candidate's fields, so its id under the
            # current formula is known too: an unchanged candidate is still
            # done, and a corrected one is not
            self.rejected.add(candidate_id(fields))

    def register_case(self, row: dict) -> None:
        self.exact.add(
            (norm_instruction(row["instruction"]), norm_buffer(row["buffer_before"]))
        )
        self.near.add(
            (instruction_token_hash(row["instruction"]), row["gold_command"].strip())
        )
        cell = (row["category"], row.get("tier", "T1"))
        self.kept_per_cell[cell] += 1

    def is_dup(self, instruction: str, buffer_before: str, command: str) -> bool:
        if (norm_instruction(instruction), norm_buffer(buffer_before)) in self.exact:
            return True
        if (instruction_token_hash(instruction), command.strip()) in self.near:
            return True
        return False


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                sys.exit(f"{path}:{lineno}: bad JSON ({exc})")


def append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _batch_journal(path: Path) -> Path:
    return path.with_name(path.name + ".batch")


def recover_append(path: Path) -> bool:
    """Redo an append that was cut short. The journal holds the batch and the length
    the file had before it, so the file is cut back to that length and the batch is
    written again, whole. Returns True if there was one to redo."""
    journal = _batch_journal(path)
    if not journal.exists():
        return False
    try:
        rec = json.loads(journal.read_text(encoding="utf-8"))
        offset, data = int(rec["offset"]), rec["data"].encode("utf-8")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        journal.unlink()        # the journal is replaced into place whole, so this is not one of ours
        return False
    with open(path, "ab"):      # the file may never have been created
        pass
    with open(path, "r+b") as fh:
        fh.truncate(offset)
        fh.seek(offset)
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    journal.unlink()
    return True


def append_rows(path: Path, rows: list[dict]) -> None:
    """All of one candidate's rows, or none of them. A resume skips a candidate
    with any row kept, so a batch that reached the file only in part would lose
    the rest of the candidate for good, and a row cut in the middle is not JSONL.
    The batch is therefore journaled first: `recover_append` finishes it on the
    next run if this write does not."""
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    recover_append(path)
    journal = _batch_journal(path)
    staged = journal.with_name(journal.name + ".tmp")
    with open(staged, "w", encoding="utf-8") as fh:
        json.dump({"offset": path.stat().st_size if path.exists() else 0, "data": data}, fh, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(staged, journal)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        view = memoryview(data.encode("utf-8"))
        while view:
            view = view[os.write(fd, view):]
        os.fsync(fd)
    finally:
        os.close(fd)
    journal.unlink()


def process_candidate(
        cand: dict,
        corpus: Corpus,
        categories: dict,
        out_path: Path,
        quarantine_path: Path,
        timeout: float,
        vim_bin: str,
        gen: dict | None = None,
) -> tuple[int, str | None]:
    """Validate one candidate scenario. Returns (n_kept, reject_reason).
    `gen` is the settings file's [generate] section (default: the shipped one)."""
    gen = gen or _GEN
    cid = id_of(cand)

    def reject(reason: str, detail: str, executed: str | None = None) -> tuple[int, str]:
        corpus.rejected.add(cid)
        append_rows(quarantine_path, [{
            "candidate_id": cid,
            "reject_reason": reason,
            "detail": detail,
            "buffer_executed": executed,
            **{k: cand.get(k) for k in CANDIDATE_FIELDS},
        }])
        return 0, reason

    why = parse_candidate(cand, categories, gen)
    if why:
        return reject("parse", why)

    command, mode = cand["command"], cand["mode"]
    screen = screen_ex(command) if mode == "ex" else screen_keys(command)
    if screen:
        return reject("excluded_scope", screen)

    if mode == "keys":
        why = screen_keys_notation(command)
        if why:
            return reject("bad_keys_notation", why)

    cursor = tuple(cursor_of(cand))
    result = run_vim(
        cand["buffer_before"], command, mode=mode, cursor=cursor,
        timeout=timeout, vim_bin=vim_bin,
    )
    executed = result["buffer_after"]
    if result["timeout"]:
        return reject("invalid", "timeout", executed)
    if executed is None:
        return reject("invalid", f"no buffer (rc={result['return_code']})", executed)
    if mode == "ex" and not result["was_valid"]:
        return reject("invalid", f"vim error (rc={result['return_code']})", executed)

    if norm_buffer(executed) != norm_buffer(cand["buffer_after"]):
        return reject(
            "mismatch",
            f"executed != claimed (executed {len(norm_buffer(executed))} lines)",
            executed,
        )
    if norm_buffer(executed) == norm_buffer(cand["buffer_before"]):
        return reject("noop", "buffer unchanged", executed)

    # Each paraphrase is checked against the corpus AND the ones of this
    # candidate already accepted: two that differ only in case are one case.
    fresh, seen = [], set()
    for ins in cand["instructions"]:
        keys = {("exact", norm_instruction(ins)), ("near", instruction_token_hash(ins))}
        if corpus.is_dup(ins, cand["buffer_before"], command) or keys & seen:
            continue
        fresh.append(ins)
        seen |= keys
    if not fresh:
        return reject("dup", "all instruction paraphrases duplicate kept cases")

    cell = (cand["category"], cand["tier"])
    seq = corpus.next_seq[cell]
    corpus.next_seq[cell] = seq + 1
    template_id = f"{cand['category']}-{cand['tier']}-{seq:03d}"

    rows = []
    for idx, instruction in enumerate(fresh):
        row = {
            "id": f"{template_id}{chr(ord('a') + idx)}",
            "category": cand["category"],
            "tier": cand["tier"],
            "instruction": instruction,
            "mode": mode,
            "buffer_before": cand["buffer_before"],
            "gold_command": command,
            "buffer_after": executed,             # as vim wrote it: a final empty line is content
            "cursor": list(cursor),
            "template_id": template_id,
            "paraphrase_group": template_id,
            "domain": cand.get("domain", "unknown"),
            "teacher": gen["teacher"],
            "source_candidate": cid,
        }
        # provenance passthrough for imported corpora (additive schema fields)
        for key in ("source", "source_corpus", "source_index",
                    "source_regex", "source_license", "source_theme"):
            if key in cand:
                row[key] = cand[key]
        rows.append(row)
    append_rows(out_path, rows)
    for row in rows:                      # cell counter counts cases
        corpus.register_case(row)
    corpus.kept.add(cid)
    return len(rows), None


# ----------------------------------------------------------------------- main

def load_taxonomy(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@contextlib.contextmanager
def single_writer(*paths: Path):
    """One generator per file it writes: the output and the reject file. Case ids come
    from a count each process keeps in memory, so two processes started on one output
    handed out the same ids. And a batch is finished by its place in the file
    (`recover_append`), so two writers of one file would cut into each other's rows."""
    with contextlib.ExitStack() as held:
        seen = set()
        for path in map(Path, paths):
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            path.parent.mkdir(parents=True, exist_ok=True)
            fh = held.enter_context(open(path.with_name(path.name + ".lock"), "w"))
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                sys.exit(f"another generator is writing {path}: a file takes one writer at a time "
                         "(two would hand out the same case ids, or cut into each other's rows)")
        yield


def main() -> None:
    # Two-pass parse: --settings supplies the defaults for the other flags,
    # so it has to be resolved on its own first.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--settings", help="settings TOML "
                                        "(default: configs/settings.toml)")
    known, _ = pre.parse_known_args()
    _cfg = load_settings(known.settings)

    ap = argparse.ArgumentParser(description=__doc__, parents=[pre],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", nargs="+", required=True,
                    help="candidate JSONL file(s) authored by the teacher")
    ap.add_argument("--taxonomy", default=str(REPO / "data" / "taxonomy.yaml"))
    ap.add_argument("--out", default=str(REPO / "data" / "generated_cases.jsonl"))
    ap.add_argument("--quarantine", default=str(REPO / "data" / "quarantine.jsonl"))
    ap.add_argument("--timeout", type=float, default=_cfg["executor"]["timeout"])
    ap.add_argument("--vim", default=_cfg["executor"]["vim_bin"])
    ap.add_argument("--retry-quarantined", action="store_true",
                    help="process candidates the quarantine already holds under the same id")
    args = ap.parse_args()
    gen = _cfg["generate"]

    taxonomy = load_taxonomy(Path(args.taxonomy))
    categories = taxonomy["categories"]
    out_path, quarantine_path = Path(args.out), Path(args.quarantine)
    with single_writer(out_path, quarantine_path):
        ingest(args, gen, categories, out_path, quarantine_path)


def ingest(args, gen, categories, out_path: Path, quarantine_path: Path) -> None:
    """Everything a run does once the output file is this process's alone."""
    for path in (out_path, quarantine_path):
        if recover_append(path):
            print(f"finished a write to {path} that an earlier run was stopped in")

    corpus = Corpus()
    corpus.load_existing(out_path, quarantine_path, categories, gen)
    if corpus.stale:
        print(f"{corpus.stale} earlier parse reject(s) pass the current rules: tried again")

    n_candidates = n_skipped = n_kept_cases = n_rejected = 0
    reject_counts: dict[str, int] = defaultdict(int)
    attempted: set[str] = set()        # once per run, retries or not

    for cand_file in args.candidates:
        for cand in iter_jsonl(Path(cand_file)):
            n_candidates += 1
            if not isinstance(cand, dict):     # a JSON line that is no object: a parse reject
                cand = {"raw": cand}
            cid = id_of(cand)
            if cid in attempted or corpus.done(cand, cid, args.retry_quarantined):
                n_skipped += 1
                continue
            attempted.add(cid)
            kept, reason = process_candidate(
                cand, corpus, categories, out_path, quarantine_path,
                args.timeout, args.vim, gen,
            )
            if reason:
                n_rejected += 1
                reject_counts[reason] += 1
            else:
                n_kept_cases += kept

    print(f"candidates     {n_candidates}")
    print(f"  skipped      {n_skipped} (already processed)")
    print(f"  rejected     {n_rejected}")
    for reason in sorted(reject_counts):
        print(f"    {reason:<18} {reject_counts[reason]}")
    print(f"  kept cases   {n_kept_cases} (paraphrases expanded)")

    print(f"\n  {'cell':<24} {'kept':>5} {'quota':>6} {'fill':>6}")
    for cat in categories:
        quotas = categories[cat].get("quotas", {})
        for tier in ("T1", "T2", "T3"):
            kept = corpus.kept_per_cell.get((cat, tier), 0)
            quota = quotas.get(tier, 0)
            fill = f"{100 * kept / quota:.0f}%" if quota else "-"
            print(f"  {cat + '-' + tier:<24} {kept:>5} {quota:>6} {fill:>6}")


if __name__ == "__main__":
    main()
