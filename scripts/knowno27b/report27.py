#!/usr/bin/env python3
"""KnowNo on the trained 27B: the report (CPU), by scripts/knowno/report.py.

By its pre-registered rules. The readings, tables and statistics are report.py's. The names
are the 27B's (k27.py), and the two sections its report added after the 4B's run are pre-registered here: the open
question in place of the menu (O, Y) and answering only on the verifier's yes (W).

    python scripts/knowno27b/report27.py --run runs/knowno27b_2026-11-14     # -> report.md, report.json
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import k27                                                        # noqa: E402


def main(argv=None):
    with k27.the_27b():
        return k27.report.main(argv)


if __name__ == "__main__":
    sys.exit(main())
