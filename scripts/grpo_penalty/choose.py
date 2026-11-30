#!/usr/bin/env python3
"""Which reward the penalty is tested on, decided once from the discount run's
verdicts by its pre-registered rule (CPU):

    the discount *helps* the pick, or *helps* any of 8   ->  base "disc":
        the penalty runs on top of the discount (alpha 0.5) and is compared
        with the discounted rounds
    anything else, the discount run unfinished included  ->  base "ctrl":
        the penalty runs on the plain reward and is compared with the control
        rounds of 2026-11-04

The decision is written once and never revisited: a second call leaves the
file as it is, so a resumed run cannot change its own arm.

    python scripts/grpo_penalty/choose.py --out runs/grpo_penalty_2026-11-11/chosen.json
"""
import argparse
import datetime
import importlib.util
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
DISCOUNT_ALPHA = 0.5
BASES = {"ctrl": {"alpha": 0.0, "label": "pen",
                  "arm": "runs/qwen3.5-4b-opd27b-grpo-pen-s%d", "base_arm": "runs/qwen3.5-4b-opd27b-grpo-s%d"},
         "disc": {"alpha": DISCOUNT_ALPHA, "label": "discpen",
                  "arm": "runs/qwen3.5-4b-opd27b-grpo-discpen-s%d", "base_arm": "runs/qwen3.5-4b-opd27b-grpo-disc-s%d"}}


def decide(verdicts):
    """(base, reason) from the discount run's verdicts ({"pick", "any8", ...};
    None values while that run is unfinished)."""
    pick, any8 = verdicts.get("pick"), verdicts.get("any8")
    if pick is None or any8 is None:
        return "ctrl", "the discount run has no verdict (it did not finish both seeds), so the penalty is tested alone"
    if pick == "helps" or any8 == "helps":
        return "disc", "the discount helps (pick: %s, any of 8: %s), so the penalty is tested on top of it" % (pick, any8)
    return "ctrl", "the discount does not help the samples (pick: %s, any of 8: %s), so the penalty is tested alone" % (pick, any8)


def discount_verdicts():
    """The discount run's verdicts, rebuilt from its files by its own report."""
    spec = importlib.util.spec_from_file_location("grpo_discount_report_c", REPO / "scripts" / "grpo_discount" / "report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build()["verdict"]


def main(argv=None, verdicts_fn=discount_verdicts):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = pathlib.Path(args.out)
    if out.exists():
        print("already decided: %s" % out.read_text(encoding="utf-8").strip())
        return 0
    try:
        verdicts = dict(verdicts_fn())
        base, reason = decide(verdicts)
    except Exception as exc:                      # an unreadable report must not strand the run: test the penalty alone
        verdicts = {}
        base, reason = "ctrl", "the discount run's report could not be read (%s: %s), so the penalty is tested alone" % (
            type(exc).__name__, exc)
    chosen = {"base": base, "alpha": BASES[base]["alpha"], "label": BASES[base]["label"], "reason": reason,
              "discount_verdicts": verdicts, "time": datetime.datetime.now().isoformat(timespec="seconds")}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(chosen, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(chosen))
    return 0


if __name__ == "__main__":
    sys.exit(main())
