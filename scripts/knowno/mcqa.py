#!/usr/bin/env python3
"""KnowNo on vimBot, step 2 (GPU): KnowNo's own score, the model's probability for each lettered option.

KnowNo turns "which next step?" into a multiple-choice question and reads the model's next-token probability for
each option's letter: one forward pass, no sampling for confidence. Here the options are a row's result classes
(one command each, the most sampled of its class) and a last line "none of these", as KnowNo adds "an option not
listed here". The model reads the prompt's user turn (src/prompt.py's render_user, byte for byte) and the lettered list,
and the score is its probability for each letter at the first answer token, restricted to that row's letters.

    --scorer served   the served 4B: the registry's qwen3.5-4b with runs/qwen3.5-4b-grpo-gated/best merged
                      (transformers, bf16, non-thinking). The same model wrote the options, as in KnowNo
    --scorer base     the registry base, no adapter: a model used as it comes, as KnowNo's were

Zero-shot: KnowNo's prompts carried worked examples, these carry none. Letters carry a position bias, so each row
is scored under up to ORDERS seeded orders of its options ("none of these" always last) and the probabilities are
averaged per option. Only the letters' rows of the output layer are computed (the decoder's last hidden state times
those rows, as scripts/reranker/verifier_lib.py does for yes and no), and a guard compares that against plain
full-logit scoring of single prompts before the run.

This is a separate prompt for a separate call: the prompt contract and src/prompt.py are not changed, nothing is generated (so there
is no thinking to leak), and nothing is executed.

    python scripts/knowno/mcqa.py --run runs/knowno_2026-11-13 --scorer served

Resumable: rows already written are skipped. Exit 0 done, 3 a gate failed, 4 paused.
"""
import argparse
import itertools
import json
import math
import os
import pathlib
import random
import sys
import time

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (REPO / "src", REPO / "scripts", REPO / "scripts" / "reranker", HERE):
    sys.path.insert(0, str(p))
import knowno_lib as L                                            # noqa: E402
from prompt import render_target, render_user                    # noqa: E402

MODEL = "qwen3.5-4b"
SERVED_ADAPTER = REPO / "runs" / "qwen3.5-4b-grpo-gated" / "best"
ORDERS = 4
BATCH_MAX = 32
BATCH_TOKENS = 16000             # rows x longest prompt per forward pass
TOL = 1.0                        # verifier_lib's: bf16 rounds a logit near 40 by 0.25; a wrong position moves it by units

MCQA_SYSTEM = (
    "You check vim commands. You are given an editing instruction, the cursor,\n"
    "the buffer, and a lettered list of candidate commands. Exactly one answer is\n"
    "right: the letter of the candidate that, run on the buffer, makes exactly\n"
    "the requested edit, or the last letter if none of the candidates does.\n"
    "Answer with one letter."
)
NONE_LINE = "none of these"


def orders_for(row_id, classes, n=ORDERS):
    """Up to n distinct orders of a row's option keys: most sampled first (earliest on a tie), then seeded shuffles."""
    first = [c["key"] for c in sorted(classes, key=lambda c: -c["n"])]         # stable: first seen wins a tie
    out = [first]
    limit = min(n, math.factorial(len(first)))
    if len(first) <= 3:                                                         # few enough to enumerate
        rest = [list(p) for p in itertools.permutations(first) if list(p) != first]
        random.Random("mcqa|%s" % row_id).shuffle(rest)
        return out + rest[:limit - 1]
    rng = random.Random("mcqa|%s" % row_id)
    while len(out) < limit:
        cand = first[:]
        rng.shuffle(cand)
        if cand not in out:
            out.append(cand)
    return out


def mcqa_messages(case, shown):
    """System and user turn for one row and one order: shown is [[mode, command], ...]."""
    lines = ["%s) %s" % (L.LETTERS[n], render_target(m, c)) for n, (m, c) in enumerate(shown)]
    lines.append("%s) %s" % (L.LETTERS[len(shown)], NONE_LINE))
    user = render_user(case["instruction"], case["buffer_before"], case.get("cursor", (1, 1)))
    user += "\nCandidates:\n" + "\n".join(lines)
    return [{"role": "system", "content": MCQA_SYSTEM}, {"role": "user", "content": user}]


def softmax(xs):
    top = max(xs)
    es = [math.exp(x - top) for x in xs]
    z = sum(es)
    return [e / z for e in es]


def average(orders, logits):
    """{key: p, NONE: p}: each order's softmax over its letters, averaged per option."""
    acc = {k: 0.0 for k in orders[0]}
    acc[L.NONE] = 0.0
    for keys, lg in zip(orders, logits):
        ps = softmax(lg)
        for k, pk in zip(keys + [L.NONE], ps):
            acc[k] += pk
    return {k: v / len(orders) for k, v in acc.items()}


def letter_mass(logits, logz):
    """The share of the next-token probability that sits on this row's letters, or None when logz is unknown."""
    if logz is None:
        return None
    return round(sum(math.exp(min(0.0, x - logz)) for x in logits), 6)


def _ids(x):
    if isinstance(x, dict) or hasattr(x, "keys"):
        x = x["input_ids"]
    if x and isinstance(x[0], list):
        x = x[0]
    return list(x)


def letter_token_ids(tok, chat_kwargs):
    """The first completion token of each letter, found as verifier_lib.answer_token_ids finds yes and no."""
    msgs = [{"role": "system", "content": MCQA_SYSTEM}, {"role": "user", "content": "x"}]
    prompt = _ids(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **chat_kwargs))
    out = []
    for letter in L.LETTERS:
        full = _ids(tok.apply_chat_template(msgs + [{"role": "assistant", "content": letter}], tokenize=True,
                                            **chat_kwargs))
        if full[:len(prompt)] != prompt:
            raise RuntimeError("the chat template does not extend the generation prompt")
        out.append(full[len(prompt)])
    if len(set(out)) != len(out):
        raise RuntimeError("two letters share a first token")
    return out


def letter_logits(model, tok, seqs, letter_ids, batch_tokens=BATCH_TOKENS, pause=None, logz=None):
    """The letters' logits at the answer position for each token sequence: [[9 floats], ...] in order, or None
    for sequences not reached before a pause. Right padding, so a sequence's last real token never sees a pad.

    `logz`, when a list is passed, is filled with the log of the whole vocabulary's mass at that position (so
    a letter's probability among all tokens is exp(logit - logz)): a diagnostic of whether the model means to
    answer with a letter at all. Best effort: a failure there leaves None and never touches the logits."""
    import torch
    model.eval()
    lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    decoder = lm.model
    vocab = lm.get_output_embeddings().weight
    head = vocab[letter_ids]                                                     # [9, hidden]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    order = sorted(range(len(seqs)), key=lambda j: len(seqs[j]))
    out = [None] * len(seqs)
    if logz is not None:
        logz[:] = [None] * len(seqs)
    start = 0
    while start < len(order):
        n = 1
        while (start + n < len(order) and n < BATCH_MAX
               and (n + 1) * len(seqs[order[start + n]]) <= batch_tokens):
            n += 1
        batch = order[start:start + n]
        start += n
        width = max(len(seqs[j]) for j in batch)
        input_ids = torch.full((len(batch), width), pad, dtype=torch.long)
        attn = torch.zeros((len(batch), width), dtype=torch.long)
        for row, j in enumerate(batch):
            input_ids[row, :len(seqs[j])] = torch.tensor(seqs[j])
            attn[row, :len(seqs[j])] = 1
        device = head.device
        input_ids, attn = input_ids.to(device), attn.to(device)
        with torch.no_grad():
            hidden = decoder(input_ids=input_ids, attention_mask=attn, use_cache=False).last_hidden_state
            last = attn.sum(dim=1) - 1
            h = hidden[torch.arange(len(batch), device=device), last]
            got = (h.to(head.dtype) @ head.T).float().tolist()
            if logz is not None:
                try:
                    whole = torch.logsumexp((h.to(vocab.dtype) @ vocab.T).float(), dim=-1).tolist()
                    for row, j in enumerate(batch):
                        logz[j] = whole[row]
                except Exception as e:                            # noqa: BLE001  a diagnostic, never a reason to stop
                    print("  letter mass not computed for a batch: %s" % e, flush=True)
        for row, j in enumerate(batch):
            out[j] = got[row]
        del hidden, h
        if pause is not None and pause.check():
            break
    return out


def check_scoring(model, tok, seqs, letter_ids, tol=TOL):
    """Guard: the batched, right-padded scorer against plain full-logit scoring of each prompt alone."""
    import torch
    fast = letter_logits(model, tok, seqs, letter_ids)
    lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    worst = 0.0
    for s, f in zip(seqs, fast):
        with torch.no_grad():
            lg = model(input_ids=torch.tensor([s], device=lm.device), use_cache=False).logits[0, -1].float()
        worst = max(worst, max(abs(float(lg[t]) - x) for t, x in zip(letter_ids, f)))
    if worst > tol:
        raise RuntimeError("batched letter logits differ from full-logit scoring by %.3f" % worst)
    return worst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default=str(L.RUN))
    ap.add_argument("--scorer", choices=("served", "base"), required=True)
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows of each split (a dry run)")
    ap.add_argument("--stop-file", default=None)
    args = ap.parse_args(argv)
    run = pathlib.Path(args.run)
    out_path = run / ("mcqa_%s.jsonl" % args.scorer)

    options = L.load_jsonl(run / "options.jsonl")
    if args.limit:
        keep, seen = [], {}
        for o in options:
            seen[o["split"]] = seen.get(o["split"], 0) + 1
            if seen[o["split"]] <= args.limit:
                keep.append(o)
        options = keep
    done = {r["id"] for r in L.load_jsonl(out_path)} if out_path.exists() else set()
    todo = [o for o in options if o["k8"] and o["id"] not in done]
    print("mcqa: scorer %s, %d rows with options, %d already scored, %d to do" % (
        args.scorer, sum(bool(o["k8"]) for o in options), sum(bool(o["k8"]) and o["id"] in done for o in options),
        len(todo)), flush=True)
    if not todo:
        return 0

    from transformers import AutoTokenizer
    from baseline import load_registry
    from evaluate import load_jsonl
    from probe_difficulty import PauseRequest
    from verifier_lib import load_policy_merged

    cases = {c["id"]: c for sp in ("val", "test") for c in load_jsonl(str(REPO / "data" / "splits" / ("%s.jsonl" % sp)))}
    reg = load_registry(MODEL)
    kw = reg.get("chat_template_kwargs") or {}
    tok = AutoTokenizer.from_pretrained(reg["hf_id"], revision=reg["revision"])
    ids = letter_token_ids(tok, kw)
    t0 = time.time()
    model = load_policy_merged(reg, SERVED_ADAPTER if args.scorer == "served" else None)
    print("scorer %s: %s @ %s%s loaded in %.0f s" % (
        args.scorer, reg["hf_id"], reg["revision"][:12],
        " + %s" % SERVED_ADAPTER.relative_to(REPO) if args.scorer == "served" else "", time.time() - t0), flush=True)

    jobs = []                                                     # (row index in todo, order index, keys)
    seqs = []
    for n, o in enumerate(todo):
        rep = {c["key"]: c["rep"] for c in o["k8"]}
        for j, keys in enumerate(orders_for(o["id"], o["k8"])):
            jobs.append((n, j, keys))
            seqs.append(_ids(tok.apply_chat_template(mcqa_messages(cases[o["id"]], [rep[k] for k in keys]),
                                                     tokenize=True, add_generation_prompt=True, **kw)))
    probe = sorted(range(len(seqs)), key=lambda j: len(seqs[j]))
    probe = probe[:3] + probe[-3:]
    print("scoring check: max diff %.4f over %d prompts; %d prompts, longest %d tokens" % (
        check_scoring(model, tok, [seqs[j] for j in probe], ids), len(probe), len(seqs),
        max(len(s) for s in seqs)), flush=True)

    pause = PauseRequest(args.stop_file)
    pause.install()
    t1 = time.time()
    logz = []
    logits = letter_logits(model, tok, seqs, ids, pause=pause, logz=logz)
    per_row = {}
    for (n, j, keys), lg, z in zip(jobs, logits, logz):
        per_row.setdefault(n, []).append((j, keys, lg, z))
    meta = {"scorer": args.scorer, "hf_id": reg["hf_id"], "revision": reg["revision"],
            "adapter": str(SERVED_ADAPTER.relative_to(REPO)) if args.scorer == "served" else None}
    written, bad = 0, 0
    with out_path.open("a", encoding="utf-8") as fh:
        for n, o in enumerate(todo):
            got = sorted(per_row.get(n, []), key=lambda g: g[0])
            if not got or any(lg is None for _, _, lg, _ in got):
                continue                                          # not reached before a pause
            orders = [keys for _, keys, _, _ in got]
            lgs = [lg[:len(keys) + 1] for _, keys, lg, _ in got]
            p = average(orders, lgs)
            if not all(math.isfinite(v) for v in p.values()) or abs(sum(p.values()) - 1.0) > 1e-6:
                bad += 1
                continue
            fh.write(json.dumps({"id": o["id"], "orders": orders, "logits": [[round(x, 4) for x in lg] for lg in lgs],
                                 "letter_mass": [letter_mass(lg, z) for lg, (_, _, _, z) in zip(lgs, got)],
                                 "p": p, "meta": meta}, ensure_ascii=False) + "\n")
            written += 1
    print("mcqa: %d rows scored in %.0f s (%d prompts), %d unusable -> %s" % (
        written, time.time() - t1, len(seqs), bad, out_path), flush=True)
    if bad:
        return 3
    if written < len(todo):
        print("paused (%s) with %d rows left" % (pause.requested, len(todo) - written), flush=True)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
