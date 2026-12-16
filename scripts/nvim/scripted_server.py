#!/usr/bin/env python3
"""The real tool server and round trip with a scripted model, for the plugin's tests.

Everything is the served code (scripts/serve/mcp_server.py, roundtrip.py, the sample
rule, the sandbox, the scope screen, the paste rendering) except the model, whose
answers come from a file:

    python scripted_server.py <answers.json>

answers.json holds {"direct": "ex: ...", "samples": ["ex: ...", ...], "question":
" ...?", "turn2": "ex: ..."}: the single answer, the sampled answers, the clarifying
question and the answer after the reply.
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "serve"))
import mcp_server                   # noqa: E402
import roundtrip                    # noqa: E402  (puts the clarify protocol on the path)
from protocol import OFFER_SYSTEM   # noqa: E402


class Scripted:
    """Answers by the kind of call, as the round trip makes them."""
    name = "scripted"

    def __init__(self, answers):
        self.answers = answers

    def render(self, messages, prefill=""):
        offer = messages[0]["content"] == OFFER_SYSTEM
        return "%s/%d|%s" % ("OFFER" if offer else "FIXED", len(messages), prefill)

    def complete(self, text, max_tokens, temperature=0.0, n=1, stop=None, seed=None):
        if n > 1:
            texts = self.answers["samples"][:n]
        elif stop == ["\n"]:
            texts = [self.answers["question"]]
        elif text.startswith("OFFER/4|"):
            texts = [self.answers["turn2"]]
        else:
            texts = [self.answers["direct"]]
        return {"texts": texts, "output_tokens": [1] * len(texts), "prompt_tokens": 1,
                "latency_s": 0.0}


def main(argv):
    with open(argv[1], encoding="utf-8") as f:
        answers = json.load(f)
    rt = roundtrip.RoundTrip(Scripted(answers), samples=8, max_agree=5)
    mcp_server.build_server(rt).run("stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
