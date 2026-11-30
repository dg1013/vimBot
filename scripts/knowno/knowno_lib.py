"""KnowNo on vimBot: options, scores, conformal sets and the systems they make (CPU, stdlib only).

KnowNo (Ren et al., 2023, "Robots That Ask For Help") scores a short menu of options, calibrates a cut-off on rows
whose right answer is known so that the options above it contain the right one at a chosen rate, answers alone when
one option survives, and otherwise has the person pick. Here:

    option      one distinct sandbox result among the first k sampled commands of a row (or, as a second reading,
                one distinct command text), plus "none of these"
    score       a probability over a row's options and "none of these":
                  V  the verifier's yes/no logit per command (the largest in a result's class), with "none" at logit 0.
                     At most one result can be right, so with independent odds e^v per class the chance that class r
                     is the right one is e^v_r / (1 + sum e^v), and that none is, 1 / (1 + sum e^v)
                  M  KnowNo's own: the model reads the options as a lettered list and the score is its probability
                     for each letter (mcqa.py)
                  F  the deployed rule's signal: the share of the k samples in the class, add-one for "none"
    truth       the class whose commands the sandbox judged right, else "none of these"
    cut-off     conformal: with n calibration rows and target 1 - eps, q is the ceil((n + 1)(1 - eps))-th smallest of
                1 - p(truth); a row's set holds every label with 1 - p <= q, and always its top label
    system      set = {none}: no command. One class and no "none": that command, no question. Otherwise the person
                is shown the classes in the set and "none of these", and picks

Nothing here runs a model or the sandbox: it reads what prep.py, mcqa.py and picker.py wrote.
"""
import collections
import hashlib
import json
import math
import pathlib
import random
import re

REPO = pathlib.Path(__file__).resolve().parents[2]
RUN = REPO / "runs" / "knowno_2026-11-13"
NONE = "none"
K = 8                                   # the deployed rule's samples: what one request draws
LEVELS = (0.70, 0.80, 0.90)             # the pre-registered targets, counting "none of these"
GRID = tuple(round(0.30 + 0.01 * i, 2) for i in range(66))      # 0.30 .. 0.95: the curve, and the matched levels
MATCH = (0.40, 0.20)                    # question rates to match: the deployed rule's and the verifier-gated ask's
LETTERS = "ABCDEFGHI"                   # at most 8 classes among 8 samples, then "none of these"
SCORES = ("V", "M_served", "M_base", "F")


def load_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def write_jsonl(path, rows):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


# ------------------------------------------------------------ options

def classes_by_result(row, k=K):
    """The distinct sandbox results among a row's first k samples, in first-seen order.

    A sample that did not parse, failed or changed nothing has no result and is no option: it can never be right.
    Each class carries its sample count, its commands, the command shown for it (the most sampled, the earliest on a
    tie), the verifier's largest logit over its commands, and whether the sandbox judged it right."""
    by = collections.OrderedDict()
    for n in range(k):
        s, res = row["samples"][n], row["results"][n]
        if s is None or res is None:
            continue
        c = by.setdefault(res, {"n": 0, "members": collections.OrderedDict()})
        c["n"] += 1
        c["members"][tuple(s)] = c["members"].get(tuple(s), 0) + 1
    out = []
    for key, c in by.items():
        members = list(c["members"].items())
        rep = max(range(len(members)), key=lambda j: (members[j][1], -j))
        right = {int(row["label"].get(m, 0)) for m, _ in members}
        if len(right) != 1:
            raise ValueError("%s: one result, two verdicts" % row["id"])
        out.append({"key": key, "n": c["n"], "rep": list(members[rep][0]), "right": right.pop(),
                    "v": max(row["score"][m] for m, _ in members),
                    "members": [[m[0], m[1], cnt] for m, cnt in members]})
    if sum(o["right"] for o in out) > 1:
        raise ValueError("%s: two results judged right" % row["id"])
    return out


def options_by_text(row, k=K):
    """The distinct command texts among a row's first k samples: no sandbox needed to list them. Several can be
    right, and one that fails is still an option."""
    by = collections.OrderedDict()
    for n in range(k):
        s = row["samples"][n]
        if s is not None:
            by[tuple(s)] = by.get(tuple(s), 0) + 1
    return [{"key": "%s: %s" % m, "n": cnt, "rep": list(m), "right": int(row["label"].get(m, 0)),
             "v": row["score"][m]} for m, cnt in by.items()]


def truth_keys(options):
    return [o["key"] for o in options if o["right"]]


def menu_key(keys):
    """A menu is the set of classes shown; "none of these" is always its last line."""
    return "|".join(sorted(keys))


def shown_order(row_id, keys):
    """The order a menu's classes are shown in: seeded by the row and the menu, so no scorer's ranking leaks into
    the letters and a picker that always says A is at chance."""
    keys = sorted(keys)
    random.Random("menu|%s|%s" % (row_id, menu_key(keys))).shuffle(keys)
    return keys


# ------------------------------------------------------------ the picker's reply

# "Pick: B", wherever it stands in the reply: the picker sometimes writes its check and its pick on one line. A
# capital letter counts when no letter follows it; a small one only when it stands alone ("a)", "b."), so that
# "Pick: a candidate that ..." names no letter. "Pick: none of these" is the menu's last line.
_PICK_RE = re.compile(r"(?i:\bpick)\s*:\s*[(\"'\[*]*\s*(?:(?i:(none)\b)|([A-I])(?![A-Za-z])|([a-i])(?=\s*(?:[).:\"'\]*]|$)))",
                      re.M)


def parse_pick(raw, keys):
    """(pick, letter) from a picker's reply. pick is the class key of the letter it names, NONE for the menu's last
    letter or the words "none of these", or "" when the reply names no letter of this menu. Read from the reply
    only, after any reasoning; the last "Pick:" in it decides."""
    text = raw.rsplit("</think>", 1)[-1]
    found = list(_PICK_RE.finditer(text))
    if not found:
        return "", ""
    m = found[-1]
    if m.group(1):
        return NONE, LETTERS[len(keys)]
    letter = (m.group(2) or m.group(3)).upper()
    n = LETTERS.find(letter)
    if n < 0 or n > len(keys):
        return "", letter
    return (NONE if n == len(keys) else keys[n]), letter


# ------------------------------------------------------------ scores

def probs_from_logits(logits):
    """{key: logit} -> {key: p, NONE: p}, with "none of these" at logit 0."""
    top = max([0.0] + list(logits.values()))
    z = math.exp(-top) + sum(math.exp(v - top) for v in logits.values())
    p = {k: math.exp(v - top) / z for k, v in logits.items()}
    p[NONE] = math.exp(-top) / z
    return p


def probs_v(options):
    return probs_from_logits({o["key"]: o["v"] for o in options})


def probs_f(options, k=K):
    """The share of the k samples in each class; the samples with no result, and one more, go to "none"."""
    p = {o["key"]: o["n"] / (k + 1) for o in options}
    p[NONE] = (k - sum(o["n"] for o in options) + 1) / (k + 1)
    return p


def probs_m(options, mcqa_row):
    """mcqa.py's probabilities for a row. A row with no option is "none" with certainty."""
    if not options:
        return {NONE: 1.0}
    p = mcqa_row["p"]
    if set(p) != {o["key"] for o in options} | {NONE}:
        raise ValueError("%s: the letters scored are not this row's options" % mcqa_row["id"])
    return dict(p)


# ------------------------------------------------------------ conformal sets

def truth_score(p, options):
    """p of the truth. With several right options (by text), the one the score likes best, as KnowNo's rule for
    several acceptable options."""
    right = truth_keys(options)
    return max(p[k] for k in right) if right else p[NONE]


def qhat(scores, eps):
    """The conformal quantile of 1 - p(truth) over the calibration rows. 1.0 when the level cannot be reached with
    this many rows: every label then enters every set."""
    n = len(scores)
    kappa = sorted(1.0 - s for s in scores)
    r = math.ceil((n + 1) * (1.0 - eps))
    return 1.0 if r > n else kappa[r - 1]


def top_label(p):
    return max(p, key=lambda y: (p[y], y != NONE, y))


def pred_set(p, q):
    """Every label whose 1 - p is at most q, and the top label, so a set is never empty."""
    c = {y for y, v in p.items() if 1.0 - v <= q}
    c.add(top_label(p))
    return c


def covered(c, options):
    right = truth_keys(options)
    return any(k in c for k in right) if right else NONE in c


def decide(p, q):
    """What the system does with a row: ("abstain", []), ("answer", [class]) or ("ask", classes, best first)."""
    c = pred_set(p, q)
    classes = sorted((y for y in c if y != NONE), key=lambda y: (-p[y], y))
    if not classes:
        return "abstain", [], c
    if len(classes) == 1 and NONE not in c:
        return "answer", classes, c
    return "ask", classes, c


def outcome(action, menu, options, pick=None):
    """What a row comes to, as 0/1: right and a wrong command given, each with a perfect picker and with the
    recorded pick. The picked pair is None when that menu was never put to the picker.

    A perfect picker takes the right class when it is on the menu and "none of these" when it is not, so it never
    hands over a wrong command from a menu. A recorded pick is a class key, NONE, or "" for a reply that names no
    letter of the menu; only a class that is not right is a wrong command given."""
    right = set(truth_keys(options))
    if action == "abstain":
        return {"perfect": 0, "picked": 0, "wrong_perfect": 0, "wrong_picked": 0}
    if action == "answer":
        hit = int(menu[0] in right)
        return {"perfect": hit, "picked": hit, "wrong_perfect": 1 - hit, "wrong_picked": 1 - hit}
    perfect = int(any(k in right for k in menu))
    if pick is None:
        return {"perfect": perfect, "picked": None, "wrong_perfect": 0, "wrong_picked": None}
    return {"perfect": perfect, "picked": int(pick in right), "wrong_perfect": 0,
            "wrong_picked": int(pick not in right and pick not in (NONE, ""))}


def run_system(ids_cal, ids_eval, options, probs, eps, picks=None):
    """One score at one level: the cut-off from the calibration rows, then every row in ids_eval.

    options, probs: {row id: ...}. picks: {(row id, menu key): pick}. Returns the cut-off and per-row records. Each
    record also carries `anyway`: the same row under "answer anyway", where a set that is only "none of these"
    gives the best-scored option's command instead of nothing (pre-registered addendum 1)."""
    q = qhat([truth_score(probs[i], options[i]) for i in ids_cal], eps)
    rows = {}
    for i in ids_eval:
        action, menu, c = decide(probs[i], q)
        pick = None if picks is None else picks.get((i, menu_key(menu)))
        got = outcome(action, menu, options[i], pick)
        anyway = got
        if action == "abstain" and options[i]:
            best = min((o["key"] for o in options[i]), key=lambda y: (-probs[i][y], y))
            anyway = outcome("answer", [best], options[i])
        rows[i] = dict(got, action=action, menu=menu, set_size=len(c), none_in_set=NONE in c,
                       covered=int(covered(c, options[i])), anyway=anyway)
    return q, rows


def _rates(rows, get):
    """right and wrong, perfect and picked, in percent; the picked pair None when a menu was not picked from."""
    n = len(rows)
    vals = [get(r) for r in rows.values()]
    whole = all(v["picked"] is not None for v in vals)
    return {"right_perfect": pct(sum(v["perfect"] for v in vals), n),
            "wrong_perfect": pct(sum(v["wrong_perfect"] for v in vals), n),
            "right_picked": pct(sum(v["picked"] for v in vals), n) if whole else None,
            "wrong_picked": pct(sum(v["wrong_picked"] for v in vals), n) if whole else None}


def summarize(rows):
    """Rates over a system's rows, in percent."""
    n = len(rows)
    if not n:
        return None
    asked = [r for r in rows.values() if r["action"] == "ask"]
    out = {"n": n,
           "coverage": pct(sum(r["covered"] for r in rows.values()), n),
           "asks": pct(len(asked), n),
           "abstains": pct(sum(r["action"] == "abstain" for r in rows.values()), n),
           "answers": pct(sum(r["action"] == "answer" for r in rows.values()), n),
           "menu_size": round(sum(len(r["menu"]) for r in asked) / len(asked), 2) if asked else None,
           "set_size": round(sum(r["set_size"] for r in rows.values()) / n, 2),
           "answered_right": pct(sum(r["perfect"] for r in rows.values() if r["action"] == "answer"),
                                 sum(r["action"] == "answer" for r in rows.values())),
           "picks_missing": sum(r["picked"] is None for r in rows.values())}
    out.update(_rates(rows, lambda r: r))
    out["anyway"] = _rates(rows, lambda r: r["anyway"])
    return out


def matched_eps(ids_cal, options, probs, target, grid=GRID):
    """The level on the grid whose question rate on the calibration rows is closest to `target`; the higher level
    on a tie. Chosen on the calibration rows only."""
    best = None
    for level in grid:
        _, rows = run_system(ids_cal, ids_cal, options, probs, round(1.0 - level, 2))
        rate = sum(r["action"] == "ask" for r in rows.values()) / len(rows)
        cand = (abs(rate - target), -level)
        if best is None or cand < best[0]:
            best = (cand, level)
    return best[1]


# ------------------------------------------------------------ statistics

def pct(a, n):
    return round(100.0 * a / n, 1) if n else None


def wilson(hits, n, z=1.96):
    """A 95% Wilson interval for a share, in percent."""
    if not n:
        return None
    ph = hits / n
    d = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / d
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return [round(100 * (mid - half), 1), round(100 * (mid + half), 1)]


def mcnemar_p(gained, lost):
    """Exact two-sided McNemar on the discordant pairs."""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(a, b, ids, n_boot=10000, seed=20261113):
    """b against a on the same rows (0/1 each): gained, lost, the difference in points with a paired bootstrap 95%
    interval, exact McNemar p, and the verdict: helps or hurts when the interval is clear of zero, else tied."""
    d = [b[i] - a[i] for i in ids]
    n = len(d)
    g, l = sum(x > 0 for x in d), sum(x < 0 for x in d)
    rng = random.Random(seed)
    boots = sorted(100.0 * sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]
    verdict = "helps" if lo > 0 else "hurts" if hi < 0 else "tied"
    return {"n": n, "gained": g, "lost": l, "diff_pts": round(100.0 * sum(d) / n, 1),
            "ci95": [round(lo, 1), round(hi, 1)], "p": mcnemar_p(g, l), "verdict": verdict}


def resplit_coverage(ids, options, probs, eps, n_cal, splits=1000, seed=20261113):
    """The guarantee where it is promised: rows dealt at random into calibration and test, many times. Returns the
    mean coverage on the test side and the share of splits at or above the target."""
    rng = random.Random("resplit|%d|%s" % (seed, eps))
    score = {i: truth_score(probs[i], options[i]) for i in ids}
    ids = list(ids)
    covs = []
    for _ in range(splits):
        rng.shuffle(ids)
        cal, test = ids[:n_cal], ids[n_cal:]
        q = qhat([score[i] for i in cal], eps)
        covs.append(sum(covered(pred_set(probs[i], q), options[i]) for i in test) / len(test))
    return {"mean": round(100 * sum(covs) / len(covs), 1),
            "at_or_above_target": round(100 * sum(c >= 1 - eps for c in covs) / len(covs), 1)}


# ------------------------------------------------------------ a run's files

KINDS = {"k8": 8, "t8": 8, "k32": 32}          # option lists in options.jsonl, and the samples each is drawn from


def load_options(run):
    """{row id: prep.py's row}, in file order."""
    return collections.OrderedDict((o["id"], o) for o in load_jsonl(pathlib.Path(run) / "options.jsonl"))


def ids_by(options):
    out = {"all": list(options), "val": [], "test": [], "choosing": [], "untouched": []}
    for i, o in options.items():
        out[o["split"]].append(i)
        if o["part"] in ("choosing", "untouched"):
            out[o["part"]].append(i)
    return out


def load_probs(run, options, score, kind="k8"):
    """{row id: {label: p}} for a score, or None when that score's file is missing or does not cover every row.
    M exists for the main reading's options only (k8)."""
    if score == "V":
        return {i: probs_v(o[kind]) for i, o in options.items()}
    if score == "F":
        return {i: probs_f(o[kind], KINDS[kind]) for i, o in options.items()}
    path = pathlib.Path(run) / ("mcqa_%s.jsonl" % score.split("_", 1)[1])
    if kind != "k8" or not path.exists():
        return None
    got = {r["id"]: r for r in load_jsonl(path)}
    if any(o["k8"] and i not in got for i, o in options.items()):
        return None
    return {i: probs_m(o["k8"], got.get(i)) for i, o in options.items()}


def load_picks(run):
    """{(row id, menu key): the picker's pick}: a class key, NONE, or "" for a reply with no letter of the menu."""
    path = pathlib.Path(run) / "picks.jsonl"
    if not path.exists():
        return {}
    return {(r["id"], r["menu_key"]): pick_of(r) for r in load_jsonl(path)}


def pick_of(row):
    """A stored pick, read again from the reply itself: the reply is the record, and the `pick` written beside it
    is what the parser of that moment made of it (pre-registered addendum 2)."""
    if "raw" in row and "shown" in row:
        return parse_pick(row["raw"], row["shown"])[0]
    return row["pick"]


def system_levels(ids_cal, options, probs):
    """The levels a score is run at: the three fixed ones and the two matched to a question rate."""
    out = collections.OrderedDict(("%d%%" % round(100 * lv), lv) for lv in LEVELS)
    for target in MATCH:
        out["asks~%d%%" % round(100 * target)] = matched_eps(ids_cal, options, probs, target)
    return out


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
