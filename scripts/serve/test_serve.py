"""Tests for scripts/serve/ (the question round trip and the MCP server).

Run:  python3 -m pytest scripts/serve          (not collected by `pytest tests/`)

No GPU and no vLLM. A scripted endpoint stands in for the model, while
the sandbox is the real one (scripts/clarify/score.execute ->
evaluate.score -> run_vim), so the rule is tested on real executions:
- prompt rendering matches the evaluation harness token for token;
- agreeing samples answer and disagreeing ones ask;
- failed samples count against agreement;
- the reply closes the dialogue, a failed reply can be retried, and an
  expired dialogue is refused without waiting for a sweep;
- a command outside the editing scope is refused, on both paths, without its text;
- the sandbox gets the settings file's timeout;
- the MCP tools round-trip in process;
- a text too long for the served context, and an endpoint that does not answer,
  come back as typed errors a client can show.
"""
import asyncio
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (REPO / "src", REPO / "scripts", REPO / "scripts" / "clarify", HERE):
    sys.path.insert(0, str(p))

import protocol as P                                   # noqa: E402
import roundtrip as RT                                 # noqa: E402

BUFFER = "alpha beta\n"


class ScriptedEndpoint:
    """Answers by call kind: the greedy single answer, the samples, the question, turn 2."""
    name = "scripted"

    def __init__(self, direct="ex: s/alpha/x/", samples=None, question=" Which word?",
                 turn2="ex: s/beta/x/"):
        self.direct, self.samples = direct, samples or ["ex: s/alpha/x/"] * 8
        self.question, self.turn2, self.calls = question, turn2, []

    def render(self, messages, prefill=""):
        """Which system prompt, how many messages, the last one, the prefill."""
        tag = "OFFER" if messages[0]["content"] == P.OFFER_SYSTEM else "FIXED"
        return "%s/%d|%s|%s" % (tag, len(messages), messages[-1]["content"], prefill)

    def complete(self, text, max_tokens, temperature=0.0, n=1, stop=None, seed=None):
        if n > 1:
            kind, texts = "samples", self.samples[:n]
        elif stop == ["\n"]:
            kind, texts = "question", [self.question]
        elif text.startswith("OFFER/4|"):               # system, user, "ask: q", the reply
            kind, texts = "turn2", [self.turn2]
        else:
            kind, texts = "direct", [self.direct]
        self.calls.append((kind, text, temperature, n))
        return {"texts": texts, "output_tokens": [3] * len(texts), "prompt_tokens": 10,
                "latency_s": 0.001}


def _rt(**kw):
    return RT.RoundTrip(ScriptedEndpoint(**kw), samples=8, max_agree=5)


def test_agreeing_samples_answer_with_the_single_answer():
    rt = _rt(samples=["ex: s/alpha/x/"] * 6 + ["keys: cwx<Esc>"] * 2)   # one result, 8 of 8
    out = rt.translate("Rename the first word", BUFFER)
    assert out["type"] == "command" and out["command"] == "s/alpha/x/" and out["mode"] == "ex"
    assert out["paste"] == ":s/alpha/x/"
    assert out["evidence"]["top"] == 8 and out["evidence"]["distinct_commands"] == 2
    assert out["rule"] == {"k": 8, "max_agree": 5, "ask": False}
    kinds = [c[0] for c in rt.ep.calls]
    assert sorted(kinds) == ["direct", "samples"]                       # no question asked
    samples_call = next(c for c in rt.ep.calls if c[0] == "samples")
    assert samples_call[2] == 1.0 and samples_call[3] == 8              # T = 1, k = 8


def test_disagreeing_samples_ask_and_the_reply_gives_the_command():
    rt = _rt(samples=["ex: s/alpha/x/"] * 4 + ["ex: s/beta/y/"] * 4)    # 4 + 4: top 4 <= 5
    out = rt.translate("Change a word", BUFFER, (1, 1))
    assert out["type"] == "question" and out["question"] == "Which word?"
    assert out["evidence"]["results"] == [4, 4] and out["rule"]["ask"] is True
    q_call = next(c for c in rt.ep.calls if c[0] == "question")
    assert q_call[1].endswith("|ask:")                                    # the "ask:" prefill
    assert q_call[1].startswith("OFFER/2|")                               # the clarify question prompt
    direct_call = next(c for c in rt.ep.calls if c[0] == "direct")
    assert direct_call[1].startswith("FIXED/2|") and direct_call[2] == 0.0   # the fixed prompt, greedy
    done = rt.reply(out["dialogue_id"], "The second one, to x.")
    assert done["type"] == "command" and done["command"] == "s/beta/x/"
    assert done["question"] == "Which word?" and done["reply"] == "The second one, to x."
    turn2 = [c for c in rt.ep.calls if c[0] == "turn2"]
    case = rt.case("Change a word", BUFFER, (1, 1), out["dialogue_id"])
    expected = rt.ep.render(P.turn2_messages(case, "Which word?", "The second one, to x."))
    assert turn2[0][1] == expected                                         # the clarify dialogue
    assert rt.reply(out["dialogue_id"], "again")["type"] == "error"       # one question, then closed


def test_failed_samples_count_against_agreement():
    rt = _rt(samples=["ex: s/zzz/q/"] * 6 + ["ex: s/alpha/x/"] * 2)     # 6 fail in vim
    out = rt.translate("Rename it", BUFFER)
    assert out["type"] == "question"
    assert out["evidence"]["failed"] == 6 and out["evidence"]["top"] == 2
    rt2 = _rt(samples=["no command"] * 8)
    assert rt2.translate("Rename it", BUFFER)["evidence"]["unparsed"] == 8


def test_an_empty_question_falls_back_to_the_answer():
    rt = _rt(samples=["ex: s/alpha/x/"] * 4 + ["ex: s/beta/y/"] * 4, question="   ")
    out = rt.translate("Change a word", BUFFER)
    assert out["type"] == "command" and out["rule"]["fallback"]


@pytest.mark.parametrize("answer", ["ex: !touch /tmp/vimbot-x", "ex: w! /tmp/vimbot-out",
                                    "ex: call system('ls')", "keys: :!ls<CR>"])
def test_a_command_outside_the_scope_is_refused_without_its_text(answer):
    rt = _rt(direct=answer)                          # the samples agree, so it answers directly
    out = rt.translate("Rename the first word", BUFFER)
    assert out["type"] == "refused" and "outside the editing scope" in out["reason"]
    assert not {"command", "paste", "completion"} & set(out)


def test_the_answer_after_a_reply_is_screened_too():
    rt = _rt(samples=["ex: s/alpha/x/"] * 4 + ["ex: s/beta/y/"] * 4, turn2="ex: w! /tmp/vimbot-out")
    q = rt.translate("Change a word", BUFFER)
    done = rt.reply(q["dialogue_id"], "the second")
    assert done["type"] == "refused" and not {"command", "paste"} & set(done)


class FlakyEndpoint(ScriptedEndpoint):
    """Turn 2 fails once, the way a model server that times out does."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.failures = 1

    def complete(self, text, max_tokens, **kw):
        if text.startswith("OFFER/4|") and self.failures:
            self.failures -= 1
            raise RuntimeError("the model endpoint did not answer")
        return super().complete(text, max_tokens, **kw)


def test_a_reply_that_fails_on_the_model_side_can_be_sent_again():
    rt = RT.RoundTrip(FlakyEndpoint(samples=["ex: s/alpha/x/"] * 4 + ["ex: s/beta/y/"] * 4),
                      samples=8, max_agree=5)
    q = rt.translate("Change a word", BUFFER)
    with pytest.raises(RuntimeError):
        rt.reply(q["dialogue_id"], "the second")
    done = rt.reply(q["dialogue_id"], "the second")
    assert done["type"] == "command" and done["command"] == "s/beta/x/"
    assert rt.reply(q["dialogue_id"], "again")["type"] == "error"     # consumed by the answer


def test_an_expired_dialogue_is_refused_even_without_a_sweep():
    rt = _rt(samples=["ex: s/alpha/x/"] * 4 + ["ex: s/beta/y/"] * 4)
    q = rt.translate("Change a word", BUFFER)
    rt._dialogues[q["dialogue_id"]]["t"] -= rt.ttl + 1              # older than its time to live
    out = rt.reply(q["dialogue_id"], "the second")
    assert out["type"] == "error" and "expired" in out["message"]


def test_the_sandbox_is_the_validation_path_with_the_settings_timeout(monkeypatch):
    from settings import load_settings
    seen = {}
    rt = _rt()

    def spy(cases, answers, timeout=5.0, workers=8):
        seen["timeout"] = timeout
        import score
        return score.execute(cases, answers, timeout=timeout, workers=workers)
    rt.execute = spy
    rt.translate("Rename the first word", BUFFER)
    assert seen["timeout"] == load_settings(None)["executor"]["timeout"]
    import score
    assert RT.RoundTrip(ScriptedEndpoint()).execute is score.execute


def test_render_is_the_harness_render(monkeypatch):
    pytest.importorskip("transformers")
    import endpoint
    from dialogue import Decoder
    ep = endpoint.load("qwen3.5-4b")

    class OneParam:
        @staticmethod
        def parameters():
            import torch
            yield torch.zeros(1)
    dec = Decoder(OneParam(), ep.tok, ep.reg)
    case = RT.RoundTrip.case("Rename the first word", BUFFER, (1, 1), "x")
    from prompt import messages_for_case
    for msgs, prefill in ((messages_for_case(case), ""), (P.turn1_messages(case), "ask:"),
                          (P.turn2_messages(case, "Which?", "That one."), "")):
        assert ep.render(msgs, prefill) == dec.render(msgs, prefill)


def test_the_mcp_tools_round_trip_in_process():
    pytest.importorskip("mcp")
    from mcp.client.client import Client
    import mcp_server
    rt = _rt(samples=["ex: s/alpha/x/"] * 4 + ["ex: s/beta/y/"] * 4)
    server = mcp_server.build_server(rt)

    async def go():
        async with Client(server) as client:
            names = sorted(t.name for t in (await client.list_tools()).tools)
            first = await client.call_tool("vimBot_translate",
                                           {"instruction": "Change a word", "buffer": BUFFER})
            q = first.structured_content
            second = await client.call_tool("vimBot_reply",
                                            {"dialogue_id": q["dialogue_id"], "reply": "the second"})
            return names, q, second.structured_content
    names, q, done = asyncio.run(go())
    assert names == ["vimBot_reply", "vimBot_translate"]
    assert q["type"] == "question" and q["question"] == "Which word?"
    assert done["type"] == "command" and done["command"] == "s/beta/x/"


def test_a_refused_sample_keeps_its_count_and_reason_and_loses_its_text():
    """The answer was screened, but the evidence beside it listed every sampled command
    as written, the ones the scope screen had refused included."""
    import json

    def execute(cases, answers, timeout, workers):
        out = {}
        for key, a in answers["x"].items():
            refused = a["command"].startswith("!")
            out[("x", key)] = {"valid": not refused, "blocked": "shell command" if refused else None,
                               "timeout": False, "buffer_after": None if refused else "b\n"}
        return out

    ev = RT.sample_evidence({"id": "x", "buffer_before": "a\n"},
                            ["ex: s/a/b/", "ex: s/a/b/", "ex: !touch MARKER", "not an answer"], execute, 5.0)
    assert (ev["refused"], ev["failed"], ev["top"], ev["unparsed"]) == (1, 2, 2, 1)
    assert {"mode": "ex", "n": 1, "status": "refused", "reason": "shell command"} in ev["commands"]
    assert {"mode": "ex", "command": "s/a/b/", "n": 2, "status": "ok"} in ev["commands"]
    assert "MARKER" not in json.dumps(ev)


class CountingEndpoint(ScriptedEndpoint):
    """Counts a prompt's characters as its tokens, with room for `allowed` of them."""

    def __init__(self, allowed, **kw):
        super().__init__(**kw)
        self.allowed = allowed

    def budget(self, text, max_tokens):
        return len(text), self.allowed


def test_a_text_too_long_for_the_model_is_an_error_before_any_request():
    rt = RT.RoundTrip(CountingEndpoint(allowed=150), samples=8, max_agree=5)
    out = rt.translate("Rename the first word", BUFFER * 40)
    assert out["type"] == "error" and "the text is too long for the model" in out["message"]
    assert rt.ep.calls == []                                   # nothing reached the model
    assert rt.translate("Rename the first word", BUFFER)["type"] == "command"   # a short one fits


def test_a_reply_too_long_for_the_model_leaves_the_question_open():
    ep = CountingEndpoint(allowed=150, samples=["ex: s/alpha/x/"] * 4 + ["ex: s/beta/y/"] * 4)
    rt = RT.RoundTrip(ep, samples=8, max_agree=5)
    q = rt.translate("Change a word", BUFFER)
    assert q["type"] == "question"
    out = rt.reply(q["dialogue_id"], "the second one, " * 20)
    assert out["type"] == "error" and "too long for the model" in out["message"]
    assert not [c for c in ep.calls if c[0] == "turn2"]        # the reply never reached the model
    done = rt.reply(q["dialogue_id"], "the second")              # a shorter reply still can
    assert done["type"] == "command" and done["command"] == "s/beta/x/"


def test_an_endpoint_without_a_token_count_is_not_checked():
    assert not hasattr(ScriptedEndpoint, "budget")
    assert _rt().translate("Rename the first word", BUFFER * 4000)["type"] == "command"


def test_the_endpoint_counts_what_the_served_context_holds():
    pytest.importorskip("transformers")
    import endpoint
    from prompt import messages_for_case
    ep = endpoint.load("qwen3.5-4b", "http://127.0.0.1:1")     # a closed port: nothing is sent
    case = RT.RoundTrip.case("Rename the first word", BUFFER, (1, 1), "x")
    used, allowed = ep.budget(ep.render(messages_for_case(case)), RT.ANSWER_MAX_TOKENS)
    assert allowed == ep.reg["max_seq_len"] - RT.ANSWER_MAX_TOKENS and 0 < used < allowed
    longer, _ = ep.budget(ep.render(messages_for_case(dict(case, buffer_before=BUFFER * 2))),
                          RT.ANSWER_MAX_TOKENS)
    assert longer > used
    out = RT.RoundTrip(ep).translate("Rename the first word", BUFFER * 2000)
    assert out["type"] == "error" and "too long for the model" in out["message"]


class DownEndpoint(ScriptedEndpoint):
    """A model server that is not running."""

    def complete(self, text, max_tokens, **kw):
        import endpoint
        raise endpoint.EndpointError("the model endpoint at http://127.0.0.1:1/v1/completions "
                                     "did not answer: connection refused")


def test_an_endpoint_that_does_not_answer_is_a_typed_error_from_a_tool():
    import endpoint
    import mcp_server
    rt = RT.RoundTrip(DownEndpoint(), samples=8, max_agree=5)
    with pytest.raises(endpoint.EndpointError):                 # the round trip itself still raises
        rt.translate("Rename the first word", BUFFER)
    out = mcp_server.answer(lambda: rt.translate("Rename the first word", BUFFER))
    assert out == {"type": "error", "message": "the model endpoint at "
                   "http://127.0.0.1:1/v1/completions did not answer: connection refused"}
    with pytest.raises(ZeroDivisionError):                      # any other fault is not hidden
        mcp_server.answer(lambda: 1 / 0)


def test_an_endpoint_that_does_not_answer_reaches_an_mcp_client_as_a_result():
    pytest.importorskip("mcp")
    from mcp.client.client import Client
    import mcp_server
    server = mcp_server.build_server(RT.RoundTrip(DownEndpoint(), samples=8, max_agree=5))

    async def go():
        async with Client(server) as client:
            return await client.call_tool("vimBot_translate",
                                          {"instruction": "Change a word", "buffer": BUFFER})
    result = asyncio.run(go())
    assert not result.is_error
    assert result.structured_content["type"] == "error"
    assert "did not answer" in result.structured_content["message"]
