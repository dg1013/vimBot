#!/usr/bin/env python3
"""Merge a LoRA adapter into its registry base and save weights vLLM can serve.

The serving plan: "Merge LoRA -> serve on vLLM". The base loads the way it loads
everywhere in this repo (baseline.load_base: bf16 on the GPU, through
AutoModelForCausalLM, i.e. the text model of the multimodal checkpoint). The
adapter merges into it, and the result is saved with the tokenizer and a
provenance marker (merge.json). Merging in bf16 rounds the adapter's fp32
update into the weights, so one greedy answer is compared before and after
the merge and the result recorded; serve/parity.py measures the whole of val.

merge.json is the completion signal serve.sh trusts, so it is written last,
after the tensors are renamed for vLLM and read back. It records the
adapter's weight digest: a later run reuses the folder only for the same
base, revision, adapter path and weights, and refuses it otherwise.

    python scripts/serve/merge_adapter.py --model qwen3.5-4b \
        --adapter runs/qwen3.5-4b-grpo-gated/best --out runs/serve/qwen3.5-4b-served
"""
import argparse
import datetime
import hashlib
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (REPO / "src", REPO / "scripts"):
    sys.path.insert(0, str(p))


HF_PREFIX, VLLM_PREFIX = "model.language_model.", "model."
TENSOR_NAMES = "%s* -> %s* (vLLM's Qwen3_5ForCausalLM); values unchanged" % (HF_PREFIX, VLLM_PREFIX)


def vllm_names(out):
    """Rename the saved tensors to the names vLLM's Qwen3_5ForCausalLM loads.

    transformers saves the text model of the multimodal checkpoint under its
    multimodal names (`model.language_model.layers...`), with a text-only
    config (`Qwen3_5ForCausalLM`). vLLM's class for that config expects
    `model.layers...` and refused the merge on 2026-10-13 ("no module or
    parameter named 'language_model'"). Names only: no value changes. The
    renamed file is written beside the old one and replaces it whole. The
    caller records the rename in merge.json."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    path = pathlib.Path(out) / "model.safetensors"
    with safe_open(str(path), "pt") as f:
        meta = f.metadata() or {}
        tensors = {(VLLM_PREFIX + k[len(HF_PREFIX):] if k.startswith(HF_PREFIX) else k): f.get_tensor(k)
                   for k in f.keys()}
    renamed = sum(1 for k in tensors if not k.startswith(HF_PREFIX))
    staged = path.with_name(path.name + ".partial")
    save_file(tensors, str(staged), metadata=dict(meta, format="pt"))
    os.replace(staged, path)
    return renamed


def check_merge(out):
    """What stops a merge folder from being served ([] when nothing does): the
    files vLLM reads are there, the weights open (a truncated file does not),
    and no tensor still carries its multimodal name."""
    from safetensors import safe_open
    out = pathlib.Path(out)
    missing = [n for n in ("config.json", "model.safetensors", "tokenizer_config.json")
               if not (out / n).exists()]
    if missing:
        return ["missing %s" % ", ".join(missing)]
    try:
        with safe_open(str(out / "model.safetensors"), "pt") as f:
            names = list(f.keys())
    except Exception as exc:                 # safetensors raises its own error types
        return ["model.safetensors does not open: %s" % exc]
    if not names:
        return ["model.safetensors holds no tensors"]
    left = sum(1 for n in names if n.startswith(HF_PREFIX))
    return ["%d tensors still named %s*" % (left, HF_PREFIX)] if left else []


def adapter_digest(adapter):
    """sha256 of the adapter's weights: what was merged, even if its folder is
    rewritten later by another run."""
    h = hashlib.sha256()
    with open(pathlib.Path(adapter) / "adapter_model.safetensors", "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def adapter_config_digest(adapter):
    """sha256 of adapter_config.json. The rank, alpha and target modules decide how the
    saved tensors are applied, so the same weights under another configuration are
    another merge: doubling lora_alpha used to leave the fingerprint as it was."""
    return hashlib.sha256((pathlib.Path(adapter) / "adapter_config.json").read_bytes()).hexdigest()


def reuse_problem(out, want):
    """Why the finished merge in `out` is not the one asked for ("" when it is). A marker
    that does not record one of the fingerprints cannot vouch for it, and is not reused."""
    have = json.loads((pathlib.Path(out) / "merge.json").read_text())
    differ = ["%s %s, not %s" % (k, have.get(k), v) for k, v in want.items() if have.get(k) != v]
    return "; ".join(differ or check_merge(out))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="qwen3.5-4b", help="registry name")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--probe-case", default=str(REPO / "data" / "splits" / "val.jsonl"),
                    help="a case file; its first row is the before/after check")
    ap.add_argument("--rename-only", action="store_true",
                    help="only rename an existing merge's tensors for vLLM")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    if args.rename_only:
        print("renamed %d tensors for vLLM in %s" % (vllm_names(out), out))
        marker = out / "merge.json"
        if marker.exists():                  # never create one: only a whole merge writes it
            m = json.loads(marker.read_text())
            m["tensor_names"] = TENSOR_NAMES
            marker.write_text(json.dumps(m, indent=1) + "\n")
        return 0
    if not args.adapter:
        sys.exit("--adapter is required to merge")
    from transformers import AutoTokenizer
    from peft import PeftModel
    from baseline import generate_predictions, load_base, load_registry, resolve_base_quant
    from evaluate import load_jsonl

    if resolve_base_quant(args.adapter):
        sys.exit("%s was trained on an NF4 base; a merge needs the bf16 base it was trained on"
                 % args.adapter)
    reg = load_registry(args.model)
    want = {"hf_id": reg["hf_id"], "revision": reg["revision"], "adapter": args.adapter,
            "adapter_sha256": adapter_digest(args.adapter),
            "adapter_config_sha256": adapter_config_digest(args.adapter)}
    if (out / "merge.json").exists():
        problem = reuse_problem(out, want)
        if problem:
            sys.exit("%s holds a finished merge that is not this one (%s): choose another --out "
                     "or remove it" % (out, problem))
        print("already merged: %s" % out)
        return 0
    tok = AutoTokenizer.from_pretrained(reg["hf_id"], revision=reg["revision"])
    model = PeftModel.from_pretrained(load_base(reg, False), args.adapter)
    model.eval()
    probe = load_jsonl(args.probe_case)[:1]
    before, _ = generate_predictions(model, tok, probe, reg)
    merged = model.merge_and_unload()
    after, _ = generate_predictions(merged, tok, probe, reg)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out), safe_serialization=True)
    tok.save_pretrained(str(out))
    vllm_names(out)
    problems = check_merge(out)
    if problems:
        sys.exit("the merge in %s failed its read-back: %s" % (out, "; ".join(problems)))
    cfg = json.loads((out / "config.json").read_text())
    marker = dict(want, architectures=cfg.get("architectures"), dtype="bfloat16",
                  probe={"id": probe[0]["id"], "adapter": before[0]["completion"],
                         "merged": after[0]["completion"],
                         "identical": before[0]["completion"] == after[0]["completion"]},
                  merged_at=datetime.datetime.now().isoformat(timespec="seconds"),
                  tensor_names=TENSOR_NAMES)
    (out / "merge.json").write_text(json.dumps(marker, indent=1) + "\n")
    print("merged %s into %s @ %s -> %s (%s); probe %s: %r vs %r" % (
        args.adapter, reg["hf_id"], reg["revision"][:12], out, marker["architectures"],
        "identical" if marker["probe"]["identical"] else "DIFFERS",
        before[0]["completion"], after[0]["completion"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
