#!/usr/bin/env python3
"""KnowNo on vimBot, step 3 (GPU): a simulated user picks from the menu.

KnowNo's person is shown the options that survived the cut-off and picks one, and its evaluation takes the pick to be
right whenever the right option is shown. On vimBot the options are vim commands, and a person who asked for a
command may not be able to tell two near misses apart. This stage measures that step instead of assuming it.

The picker is the audited simulated user's model and settings, unchanged (scripts/clarify/simulate.py: the registry's
qwen3.5-9b in NF4, greedy, thinking budget-forced to 1,024 tokens; its Generator and reply_batch are used as they
are). Only its task is new. It sees what that simulated user sees: the request, the cursor, the buffer before, the
buffer it wants after and the exact changes, and never the gold command. It is shown a lettered list: one command per
class on the menu, in an order seeded by the row and the menu (knowno_lib.shown_order), then "none of these". It
answers with one letter. So this picker knows the result it wants and reads vim as well as the 9B does with that
budget; a person may read it better or worse. Whether a pick is right is the sandbox's verdict on that class, which
the picker never sees.

Nothing is executed here and nothing is shown that real use could not show: commands only, no results.

    python scripts/knowno/picker.py --run runs/knowno_2026-11-13 --tier full

Resumable (picks already written are skipped) and pausable (the stop file, or a signal: the batch in flight finishes).
Exit codes, as the drivers read them: 0 done, 3 a gate failed (fewer than GATE of the first picks parsed), 4 paused,
5 the pace fell threefold (something else wants the card), 6 not started (it would end after --deadline).
"""
import argparse
import datetime
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (REPO / "src", REPO / "scripts", REPO / "scripts" / "clarify", HERE):
    sys.path.insert(0, str(p))
import knowno_lib as L                                            # noqa: E402
from prompt import render_target                                  # noqa: E402
from protocol import cursor_char, visible_diff                    # noqa: E402

THINK_BUDGET = 1024              # the audited simulated user's
REPLY_MAX_TOKENS = 160           # simulate.REPLY_MAX_TOKENS: a one-sentence check, then the pick
BATCH_MAX = 16                   # as the simulated user ran on 2026-11-08
BATCH_TOKENS = 40000             # rows x (prompt + thinking + reply) per batch: holds the card's memory down
GATE = 0.75                      # of the first GATE_N picks must parse
GATE_N = 32
RATE_S = 4.6                     # seconds a pick, before any has been timed (2026-11-08: 4.3-4.5)
PAGING_MIB = 23000               # the card pages to RAM past about 23,500 MiB

PICK_SYSTEM = (
    "You are playing the user of an editing assistant, to help evaluate it.\n"
    "You asked for an edit to a text buffer, and you know exactly the result\n"
    "you want: you are shown the buffer before and after the edit you have\n"
    "in mind. The assistant is not sure which vim command does it, so it\n"
    "shows you a lettered list of candidate commands. The last letter is\n"
    "always \"none of these\".\n"
    "\n"
    "Pick the candidate that, run in vim on the buffer before with the cursor\n"
    "where it is, gives exactly the result you want. If no candidate does,\n"
    "pick the last letter.\n"
    "\n"
    "Rules:\n"
    "- Work out what each candidate does to the buffer and compare that with\n"
    "  the exact changes listed. A candidate that changes too much, too\n"
    "  little or the wrong place is wrong, however reasonable it looks.\n"
    "- A candidate that begins \"ex:\" is typed on vim's command line. One\n"
    "  that begins \"keys:\" is typed in normal mode, where <Esc>, <CR> and\n"
    "  the like stand for those keys.\n"
    "- Do not go by the wording of your request alone: the result is what\n"
    "  you want.\n"
    "\n"
    "Write exactly two lines. First \"Check: \" and one sentence on what your\n"
    "pick does that the others do not. Then \"Pick: \" and one letter."
)
NONE_LINE = "none of these"


def menu_lines(shown):
    """The lettered list: one command per class in `shown` ([[mode, command], ...]), then "none of these"."""
    lines = ["%s) %s" % (L.LETTERS[n], render_target(m, c)) for n, (m, c) in enumerate(shown)]
    lines.append("%s) %s" % (L.LETTERS[len(shown)], NONE_LINE))
    return lines


def pick_user_turn(case, shown):
    line, col = case.get("cursor", (1, 1))
    return (
        "Your request: %s\n"
        "The cursor is on line %d, column %d (%s).\n\n"
        "Buffer before:\n<<<\n%s\n>>>\n\n"
        "Buffer after (the result you want):\n<<<\n%s\n>>>\n\n"
        "Exactly what changes (lines in quotes, so spaces at the ends are visible; "
        "columns count characters from 1):\n%s\n\n"
        "The assistant's candidates:\n%s\n\n"
        "Your pick:" % (case["instruction"], line, col, cursor_char(case), case["buffer_before"],
                        case["buffer_after"], visible_diff(case["buffer_before"], case["buffer_after"]),
                        "\n".join(menu_lines(shown))))


def pick_messages(case, shown):
    return [{"role": "system", "content": PICK_SYSTEM}, {"role": "user", "content": pick_user_turn(case, shown)}]


parse_pick = L.parse_pick          # the reply's "Pick: X": the library's, so the report reads replies the same way


def jobs_for(run, tier, limit=0):
    """The menus of a tier still to be picked from: [(row id, keys as shown, commands as shown)]."""
    options = {o["id"]: o for o in L.load_jsonl(run / "options.jsonl")}
    done = done_keys(run / "picks.jsonl")
    seen, jobs, total = set(), [], 0
    per_split = {}
    for m in L.load_jsonl(run / ("menus_%s.jsonl" % tier)):
        i, key = m["id"], L.menu_key(m["menu"])
        if (i, key) in seen:
            continue
        seen.add((i, key))
        sp = options[i]["split"]
        per_split[sp] = per_split.get(sp, 0) + 1
        if limit and per_split[sp] > limit:
            continue
        total += 1
        if (i, key) in done:
            continue
        rep = {c["key"]: c["rep"] for c in options[i]["k8"]}
        keys = L.shown_order(i, m["menu"])
        jobs.append((i, keys, [rep[k] for k in keys]))
    return jobs, total


def done_keys(path):
    path = pathlib.Path(path)
    if not path.exists():
        return set()
    return {(r["id"], r["menu_key"]) for r in L.load_jsonl(path)}


def timed_rate(path):
    """Seconds a pick so far, from the picks on disk; RATE_S before any."""
    path = pathlib.Path(path)
    if path.exists():
        got = [r["latency_s"] for r in L.load_jsonl(path)]
        if len(got) >= GATE_N:
            return statistics.fmean(got)
    return RATE_S


def deadline_epoch(hhmm, now=None):
    """The next time the clock reads hh:mm, as epoch seconds."""
    now = now or datetime.datetime.now()
    h, m = (int(x) for x in hhmm.split(":"))
    at = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if at <= now:
        at += datetime.timedelta(days=1)
    return at.timestamp()


def batches(order, n_tokens, budget, batch_tokens, batch_max=BATCH_MAX):
    """Consecutive runs of `order` (shortest prompts first) whose rows x (longest prompt + thinking + reply) stays
    within batch_tokens. A row too long for that goes alone."""
    out, cur = [], []
    for j in order:
        width = max([n_tokens[j]] + [n_tokens[x] for x in cur]) + budget + REPLY_MAX_TOKENS
        if cur and (len(cur) + 1 > batch_max or (len(cur) + 1) * width > batch_tokens):
            out.append(cur)
            cur = []
        cur.append(j)
    if cur:
        out.append(cur)
    return out


def card_mib():
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=20).stdout.split()[0])
    except Exception:                                             # noqa: BLE001  a reading, never a reason to stop
        return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default=str(L.RUN))
    ap.add_argument("--tier", required=True, help="reads menus_<tier>.jsonl")
    ap.add_argument("--model", default="qwen3.5-9b", help="registry name of the picker")
    ap.add_argument("--think-budget", type=int, default=THINK_BUDGET)
    ap.add_argument("--batch-tokens", type=int, default=BATCH_TOKENS)
    ap.add_argument("--limit", type=int, default=0, help="only the first N menus of each split (a dry run)")
    ap.add_argument("--deadline", default=None, help="hh:mm: do not start a tier that would end after it")
    ap.add_argument("--stop-file", default=None)
    args = ap.parse_args(argv)
    run = pathlib.Path(args.run)
    out_path = run / "picks.jsonl"

    jobs, total = jobs_for(run, args.tier, args.limit)
    print("picker: tier %s, %d menus, %d already picked, %d to do; think budget %d" % (
        args.tier, total, total - len(jobs), len(jobs), args.think_budget), flush=True)
    if not jobs:
        return 0
    if args.deadline:
        rate = timed_rate(out_path)
        need = len(jobs) * rate * 1.1 + 120
        if time.time() + need > deadline_epoch(args.deadline):
            print("picker: tier %s not started: %d picks at %.1f s would take %.0f min, past %s" % (
                args.tier, len(jobs), rate, need / 60, args.deadline), flush=True)
            return 6

    from transformers import AutoTokenizer
    from baseline import base_quant_name, load_base, load_registry, stop_token_ids
    from evaluate import load_jsonl
    from probe_difficulty import PauseRequest
    from simulate import Generator, reply_batch
    import torch

    cases = {c["id"]: c for sp in ("val", "test") for c in load_jsonl(str(REPO / "data" / "splits" / ("%s.jsonl" % sp)))}
    reg = load_registry(args.model)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(reg["hf_id"], revision=reg["revision"])
    tok.padding_side = "left"
    model = load_base(reg, True)
    model.eval()
    print("picker %s @ %s (%s) loaded in %.0f s" % (reg["hf_id"], reg["revision"][:12], base_quant_name(True),
                                                    time.time() - t0), flush=True)
    kwargs = dict(reg.get("chat_template_kwargs") or {})
    kwargs["enable_thinking"] = args.think_budget > 0
    gen = Generator(model, tok, stop_token_ids(tok, reg.get("stop")))
    meta = {"model": reg["name"], "hf_id": reg["hf_id"], "revision": reg["revision"], "base": base_quant_name(True),
            "think_budget": args.think_budget}

    texts = [tok.apply_chat_template(pick_messages(cases[i], shown), tokenize=False, add_generation_prompt=True,
                                     **kwargs) for i, _, shown in jobs]
    n_tokens = [len(tok(t)["input_ids"]) for t in texts]
    order = sorted(range(len(jobs)), key=lambda j: n_tokens[j])

    pause = PauseRequest(args.stop_file)
    pause.install()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    budget = args.batch_tokens
    n_done, parsed, base_pace, slow = 0, 0, [], 0
    t_start = time.time()
    todo = order
    with out_path.open("a", encoding="utf-8") as fh:
        while todo:
            batch = batches(todo, n_tokens, args.think_budget, budget)[0]
            todo = todo[len(batch):]
            torch.cuda.reset_peak_memory_stats()
            t1 = time.perf_counter()
            results = reply_batch(gen, tok, [texts[j] for j in batch], args.think_budget)
            latency = (time.perf_counter() - t1) / len(batch)
            for j, res in zip(batch, results):
                i, keys, shown = jobs[j]
                pick, letter = parse_pick(res["raw"], keys)
                parsed += pick != ""
                fh.write(json.dumps({
                    "id": i, "menu_key": L.menu_key(keys), "tier": args.tier, "shown": keys, "commands": shown,
                    "pick": pick, "letter": letter, "raw": res["raw"], "think": res["think"],
                    "think_tokens": res["think_tokens"], "forced": res["forced"],
                    "reply_tokens": res["reply_tokens"], "prompt_tokens": n_tokens[j],
                    "latency_s": round(latency, 3), "simulator": meta}, ensure_ascii=False) + "\n")
            fh.flush()
            n_done += len(batch)
            peak = torch.cuda.max_memory_allocated() / 2 ** 20
            used = card_mib()
            print("  %d/%d  %.2f s/pick  batch %d x %d tokens  peak %.0f MiB, card %d MiB  eta %.0f min" % (
                n_done, len(jobs), latency, len(batch), max(n_tokens[j] for j in batch), peak, used,
                (time.time() - t_start) / n_done * (len(jobs) - n_done) / 60), flush=True)
            if used > PAGING_MIB and budget > 8000:
                budget //= 2
                print("  the card is at %d MiB: batches halved to %d tokens" % (used, budget), flush=True)
            if n_done >= min(GATE_N, len(jobs)) and n_done - len(batch) < GATE_N and parsed < GATE * n_done:
                print("gate: only %d of the first %d picks parsed" % (parsed, n_done), flush=True)
                return 3
            if len(base_pace) < 3:
                base_pace.append(latency)
            else:
                slow = slow + 1 if latency > 3 * statistics.median(base_pace) else 0
                if slow >= 2:
                    print("the pace fell: %.1f s a pick against %.1f at the start" % (
                        latency, statistics.median(base_pace)), flush=True)
                    return 5
            if pause.check():
                print("paused (%s) after %d picks" % (pause.requested, n_done), flush=True)
                return 4
    print("done: %d picks in %.0f s, %d parsed -> %s" % (n_done, time.time() - t_start, parsed, out_path), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
