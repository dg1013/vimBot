#!/usr/bin/env python3
"""KnowNo on the trained 27B (CPU): the menus one score's system shows, by scripts/knowno/menus.py.

The levels are the 27B's: the three fixed ones, and the two whose question rate on val is closest to what the rule
and the verifier-gated ask ask there (k27.MATCH). menus.py run by itself would aim at the 4B's 40% and 20%.

    python scripts/knowno27b/menus27.py --run runs/knowno27b_2026-11-14 --tier v      # -> menus_v.jsonl
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import k27                                                        # noqa: E402
import menus                                                      # noqa: E402  scripts/knowno's, on the path by k27


def main(argv=None):
    with k27.the_27b():
        return menus.main(argv)


if __name__ == "__main__":
    sys.exit(main())
