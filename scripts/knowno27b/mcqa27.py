#!/usr/bin/env python3
"""KnowNo on the trained 27B, step 2 (GPU): KnowNo's own score from the 27B, by scripts/knowno/mcqa.py.

The trained 27B reads the prompt's user turn and its own sampled commands as a lettered list ending in "none of these",
and the score is its probability for each letter at the first answer token. Prompt, orders, averaging and the
scoring guard are mcqa.py's, unchanged. What differs is the model: the registry's qwen3.5-27b held in NF4 with
runs/qwen3.5-27b-sft-distill/best as a LoRA, unmerged, which is what it was trained on and is served with
(k27.load_27b). Non-thinking, and nothing is generated or executed.

It writes mcqa_served.jsonl: in scripts/knowno's files "served" names the model that wrote the options.

    python scripts/knowno27b/mcqa27.py --run runs/knowno27b_2026-11-14

Resumable: rows already written are skipped. Exit 0 done, 3 a gate failed, 4 paused.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import k27                                                        # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    with k27.the_27b():
        return k27.mcqa.main(["--scorer", "served"] + argv)


if __name__ == "__main__":
    sys.exit(main())
