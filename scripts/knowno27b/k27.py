#!/usr/bin/env python3
"""KnowNo on the trained 27B: scripts/knowno's stages, pointed at the 27B (stdlib only).

scripts/knowno measured a KnowNo-style menu on the served 4B. Nothing in its method names a model: the options are
a row's sampled commands, the scores are a verifier's and the model's own, the picker is the simulated user. So
the 27B's run is the same code with other inputs, and this module holds every difference:

    rows      the trained 27B's first 8 served samples (2026-11-05), their sandbox results, the same verifier's
              scores, and its one open-question dialogue per row (2026-11-06), by the loaders its own reports use
    scorer    the registry's qwen3.5-27b held in NF4 with runs/qwen3.5-27b-sft-distill/best as a LoRA, unmerged:
              the weights it was trained on and is served with. Its letters are the "served" score's file
    names     "the trained 27B" where the 4B's report says "the served 4B", and "the 5-of-8 rule": the rule is
              deployed on the 4B, and on the 27B it is a measurement (2026-11-06)
    sections  the open question in place of the menu, and answering only on the verifier's yes, were added to the
              4B's report after its run. Here both are pre-registered

the_27b() rebinds those names in scripts/knowno's modules for as long as it is entered and puts them back after, as
scripts/sys4b does to the 27B's stages. prep27.py, mcqa27.py and report27.py each enter it and call the stage's own
main(); menus.py and picker.py name no model and are run as they are, with --run.
"""
import collections
import contextlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (REPO / "scripts" / "knowno", REPO / "scripts" / "sys4b", HERE):
    sys.path.insert(0, str(p))
import knowno_lib as L                                            # noqa: E402
import mcqa                                                       # noqa: E402
import prep                                                       # noqa: E402
import report                                                     # noqa: E402

RUN = REPO / "runs" / "knowno27b_2026-11-14"
MODEL = "qwen3.5-27b"
ADAPTER = REPO / "runs" / "qwen3.5-27b-sft-distill" / "best"
RULE = "the 5-of-8 rule"
# The question rates the two matched levels aim at: what the rule and the verifier-gated ask ask on the 545 val rows
# with these same 8 samples (235 and 134 rows). The 4B's run aimed at its own systems' 40% and 20%.
MATCH = (0.431, 0.246)
SCORES = ("V", "M_served", "F")                 # the base 27B's letters are not run (pre-registered)
# One prompt per forward pass. The smoke scored 16 rows in batches of 4 and a letter's logit came out up to 0.875 from
# scoring its prompt alone, against a guard of 1.0 (the 4B's two passes read 0.31 and 0.50). Scored alone the two
# agree exactly, at 0.38 s a prompt instead of 0.26.
BATCH_MAX = 1
NAMES = {"V": "V, the verifier", "M_served": "M, the trained 27B's letters", "M_base": "M, the base 27B's letters",
         "F": "F, the share of samples"}
MATCHED = (("asks~43%", RULE), ("asks~25%", "the verifier-gated ask"))
TEXT = {
    "student": "the trained 27B",
    "matched": ("Each KnowNo row is at the level whose question rate on val is closest to 43.1% or to 24.6% (the "
                "rule's and the verifier-gated ask's on val, with these same 8 samples). Nothing: rows where no "
                "command is handed over.\n"),
    "earlier": "The 2026-11-06 and 2026-11-07 reports give them as means over 20 draws of 8 samples.",
    "yes_only_title": "## W: no questions at all, answer only when the verifier says yes to its pick\n",
    "yes_only_intro": ("Pre-registered as a description: the bottom of the curve below, where every set is its top "
                       "label alone. The system gives its best-scored command when that outscores \"none of "
                       "these\", and nothing otherwise. No menu, no person, no cut-off to calibrate.\n"),
    "open_title": "## O: KnowNo's trigger with the open question in place of the menu\n",
    "open_intro": ("Pre-registered (readings O and Y). The 2026-11-06 ask run put the open question to every row "
                   "(the 27B's question, the simulated user's reply in words, the 27B's command after it), so where "
                   "a system asks, the row comes to what that one dialogue came to. The rows of the rule and of the "
                   "verifier-gated ask are built the same way. No model is called and nothing is executed.\n"),
}
_HAVE_4B = report.have_now


def have_now(options):
    """report.have_now with the rule under the name it has on the 27B."""
    return collections.OrderedDict(
        (RULE if name == "the deployed 5-of-8 rule" else name, v) for name, v in _HAVE_4B(options).items())


def rows_27b(run, cases):
    """In place of report4b.rows_a (the served 4B's rows): the trained 27B's, by the loader its own reports use.
    `run` is the 4B arm's folder and is not read."""
    import report4b as R4
    with R4.the_27b():
        return R4.F.trained_rows(cases)


def load_27b(reg, adapter=None):
    """In place of verifier_lib.load_policy_merged: the registry's weights held in NF4 with the adapter as a LoRA,
    unmerged (merging into 4-bit weights would requantize them). The input embedding goes to system RAM as it did in
    training (scripts/qlora27b), which leaves the card about 2.4 GiB more."""
    sys.path.insert(0, str(REPO / "scripts"))
    sys.path.insert(0, str(REPO / "scripts" / "qlora27b"))
    import train_27b as W
    from baseline import load_base
    model = W.patched_load_base(load_base)(reg, True)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    return model


def rebound():
    """[(module, name, the 27B's value)]: every name of scripts/knowno's that differs for the 27B."""
    import report4b as R4
    import verifier_lib
    return [(L, "RUN", RUN), (L, "SCORES", SCORES), (L, "MATCH", MATCH),
            (R4, "rows_a", rows_27b),
            (mcqa, "MODEL", MODEL), (mcqa, "SERVED_ADAPTER", ADAPTER), (mcqa, "BATCH_MAX", BATCH_MAX),
            (verifier_lib, "load_policy_merged", load_27b),
            (report, "NAMES", NAMES), (report, "MATCHED", MATCHED), (report, "TEXT", TEXT),
            (report, "PICKED_SCORES", ("V", "M_served")), (report, "have_now", have_now)]


@contextlib.contextmanager
def the_27b():
    """scripts/knowno's stages read the 27B's names for a while, then their own again."""
    names = rebound()
    saved = [(m, n, getattr(m, n)) for m, n, _ in names]
    for m, n, v in names:
        setattr(m, n, v)
    try:
        yield
    finally:
        for m, n, v in saved:
            setattr(m, n, v)
