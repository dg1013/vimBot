#!/usr/bin/env python3
"""KnowNo on the trained 27B, step 0 (CPU): scripts/knowno/prep.py on the 27B's rows.

Each row's options and their truth, and what the systems we have do on the same first 8 samples: the single answer, the
5-of-8 rule, the verifier-gated ask and the verifier's pick. The rows are the trained 27B's, read by the loader its
own reports use (scripts/retr27b/fewer.py's trained_rows): the ask run's turns (2026-11-06) and the served pass's
32 samples with their scores and verdicts (2026-11-05). Nothing is sampled, scored or executed here.

    python scripts/knowno27b/prep27.py --run runs/knowno27b_2026-11-14      # -> options.jsonl, menus_full.jsonl
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import k27                                                        # noqa: E402


def main(argv=None):
    with k27.the_27b():
        return k27.prep.main(argv)


if __name__ == "__main__":
    sys.exit(main())
