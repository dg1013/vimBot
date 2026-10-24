"""Does a row's answer depend on letter case, and does its instruction say so?

`case_profile(row, gold_norm)` gives the signals it found and a risk: "ambiguous" when a case word such as
"capitalize" has two readings that give different buffers, "unstated" when the pattern matches one case only, the
buffer holds the other and the instruction never says case matters, "relevant" when case matters and the instruction
says so, and "" when case plays no part. restore_dropped.py repairs the "unstated" rows with the case clause, and
tests/test_case_clause.py checks that every clause it writes states the case.
"""
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from executor import run_vim              # noqa: E402
from evaluate import _norm                # noqa: E402


# ------------------------------------------------------- case sensitivity
#
# Letter case is the axis the audits found most often carried a genuine
# ambiguity: "capitalize" reads as initial-capital OR as all-caps, and the two
# produce different buffers. Worse, the corpus uses the word BOTH ways -- in
# one test row "capitalize" means ALL CAPS, in another an INITIAL CAP -- so no
# model can learn which is meant. Flagged here so a reviewer can go straight
# at them.

_CASE_CMD = [
    (re.compile(r"gU"), "gU uppercase operator"),
    (re.compile(r"gu"), "gu lowercase operator"),
    (re.compile(r"g~"), "g~ toggle operator"),
    (re.compile(r"\\U"), "\\U uppercase-rest"),
    (re.compile(r"\\L"), "\\L lowercase-rest"),
    (re.compile(r"\\u"), "\\u uppercase-next"),
    (re.compile(r"\\l"), "\\l lowercase-next"),
    (re.compile(r"\\c(?![a-zA-Z])"), "\\c force case-insensitive"),
    (re.compile(r"\\C(?![a-zA-Z])"), "\\C force case-sensitive"),
    (re.compile(r"sort!?\s+[a-z]*i"), "sort i (case-insensitive)"),
    (re.compile(r"s/[^/]*/[^/]*/[a-z]*i"), "s///i (case-insensitive)"),
]
_CASE_WORD = re.compile(
    r"\b(capitali[sz]\w*|upper[- ]?cas\w*|lower[- ]?cas\w*|title[- ]?cas\w*|"
    r"camel[- ]?cas\w*|pascal[- ]?cas\w*|snake[- ]?cas\w*|all ?caps|"
    r"case[- ]insensitiv\w*|case[- ]sensitiv\w*|flip the case|toggle the case|"
    r"swap the case|first letter|initial letter)\b", re.I)
_CAP_WORD = re.compile(r"\bcapitali[sz]\w*\b", re.I)


def _alt_case_spellings(cmd):
    """The other reading of a 'capitalize' instruction, as a command."""
    out = []
    if "\\U" in cmd:
        out.append(cmd.replace("\\U", "\\u"))
    elif "\\u" in cmd:
        out.append(cmd.replace("\\u", "\\U"))
    if re.search(r"gU[lh]", cmd):
        out.append(re.sub(r"gU[lh]", "gUiw", cmd))
    elif "gUiw" in cmd:
        out.append(cmd.replace("gUiw", "gUl"))
    return out


_QUOTED = re.compile(r"""['"‘’“”]([A-Za-z][A-Za-z0-9 _-]{0,24})['"‘’“”]""")


def _case_is_shown(ins):
    """Does the instruction state the case without using a case word?

    One way only, and it is unmistakable: two quoted literals that are the
    same word in different case -- "contain both a 'Q' and a 'q'". The
    contrast IS the statement.

    A capitalised literal on its own is NOT enough, and counting it was a
    detector bug (2026-09-05). "Keep only lines containing 'QRS'"
    shows a capitalised string but never says the match is case-sensitive;
    a reader may take the capitals as incidental spelling, which is exactly
    the ambiguity this check exists to find. That branch was hiding 65
    case-dependent rows behind an assumption the corpus standard does not
    make -- the standard is that the instruction says case-sensitive, says
    case-insensitive, or names the letters as capitals.
    """
    lits = _QUOTED.findall(ins)
    return any(a != b and a.lower() == b.lower()
               for i, a in enumerate(lits) for b in lits[i + 1:])


# Widened 2026-09-05: the earlier list missed phrasings such as "with a
# capital" before a letter, the hyphenated "all-caps", and the compound-case
# names, which were all read as silent and so produced false flags on rows
# that do state the case.
_SAYS_CASE = re.compile(
    r"\b(capitali[sz]\w*|capitals?|upper[- ]?cas\w*|lower[- ]?cas\w*|"
    r"case[- ]sensitiv\w*|case[- ]insensitiv\w*|small letter\w*|"
    r"all[- ]?caps|camel[- ]?case|snake[- ]?case|title[- ]?case|"
    r"pascal[- ]?case|regardless of case|either case|any case|"
    r"ignoring case)\b", re.I)


def _match_sensitivity_matters(row, gold_norm):
    """Would reading the pattern case-INSENSITIVELY change the answer?

    This is the case question the wording usually leaves out. The mined regex (regular expression)
    rows quote a lowercase literal -- "delete lines that mention 'owl'
    twice" -- over a buffer that deliberately also holds OWLOWL, so the
    distinction is exercised while nothing in the sentence names it.
    """
    cmd, mode = row["gold_command"], row.get("mode", "ex")
    alt = None
    if mode == "ex":
        m = re.match(r"^([^/]*)(s|g|v)/(.*)$", cmd)
        if m:
            alt = m.group(1) + m.group(2) + "/\\c" + m.group(3)
    else:
        m = re.match(r"^(.*?)([/?])(.+?)(<CR>|\r)(.*)$", cmd)
        if m:
            alt = (m.group(1) + m.group(2) + "\\c" + m.group(3)
                   + m.group(4) + m.group(5))
    if not alt:
        return None
    res = run_vim(row["buffer_before"], alt, mode=mode,
                  cursor=tuple(row.get("cursor") or (1, 1)))
    if res.get("blocked") or not res.get("was_valid"):
        return None
    return alt if _norm(res.get("buffer_after")) != gold_norm else None


def case_profile(row, gold_norm):
    """(signals, risk) -- 'ambiguous', 'unstated', 'relevant' or ''."""
    cmd, ins = row["gold_command"], row.get("instruction", "")
    signals = [label for rx, label in _CASE_CMD if rx.search(cmd)]
    word = _CASE_WORD.search(ins)
    if word:
        signals.append("wording: " + word.group(0))

    # the match-sensitivity axis, whether or not a case word appears
    alt = _match_sensitivity_matters(row, gold_norm)
    if alt:
        if _SAYS_CASE.search(ins) or _case_is_shown(ins):
            signals.append("match is case-sensitive, and the instruction "
                           "shows or states the case")
        else:
            signals.append("the pattern only matches ONE case and the buffer "
                           "holds the other, but the instruction never says "
                           "case matters (case-insensitive reading diverges: "
                           + alt + ")")
    if not signals:
        return [], ""
    risk = ("unstated"
            if (alt and not _SAYS_CASE.search(ins) and not _case_is_shown(ins))
            else "relevant")
    if _CAP_WORD.search(ins):
        for alt in _alt_case_spellings(cmd):
            res = run_vim(row["buffer_before"], alt,
                          mode=row.get("mode", "ex"),
                          cursor=tuple(row.get("cursor") or (1, 1)))
            if res.get("blocked") or not res.get("was_valid"):
                continue
            if _norm(res.get("buffer_after")) != gold_norm:
                signals.append("the other reading of \u201ccapitalize\u201d gives a "
                               "different buffer: " + alt)
                risk = "ambiguous"
                break
    return signals, risk
