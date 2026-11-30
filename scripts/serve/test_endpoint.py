"""Tests for scripts/serve/endpoint.py: what one request sends and how its tokens are counted.

Run:  python3 -m pytest scripts/serve          (not collected by `pytest tests/`)

No server: urlopen is replaced by a recorded reply.
"""
import json
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (REPO / "src", REPO / "scripts", HERE):
    sys.path.insert(0, str(p))

import endpoint as E                                   # noqa: E402

EOS = 9


class _WordTok:
    """A tokenizer that encodes any text as ONE token: re-encoding a reply then says one token
    however many the model generated, which is the miscount the endpoint must not make."""
    eos_token_id = EOS

    def encode(self, text, add_special_tokens=False):
        return [len(text)]


class _Reply:
    def __init__(self, payload):
        self.payload = payload

    def read(self):
        return json.dumps(self.payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _endpoint(monkeypatch, choices):
    sent = {}

    def urlopen(req, timeout):
        sent.update(json.loads(req.data.decode("utf-8")))
        return _Reply({"choices": choices, "usage": {"prompt_tokens": 11}})
    monkeypatch.setattr(E.urllib.request, "urlopen", urlopen)
    return E.Endpoint("http://127.0.0.1:1", "served", {"stop": []}, _WordTok()), sent


def test_output_tokens_are_the_generated_ids_less_a_final_stop(monkeypatch):
    ep, sent = _endpoint(monkeypatch, [
        {"index": 1, "text": "ex: %d", "token_ids": [4, 5, 6, 7]},            # cut by max_tokens
        {"index": 0, "text": "foo", "token_ids": [1, 2, 3, EOS]}])             # three tokens, then EOS
    r = ep.complete("prompt", max_tokens=4, n=2)
    assert sent["return_token_ids"] is True and sent["stop_token_ids"] == [EOS]
    assert r["texts"] == ["foo", "ex: %d"] and r["output_tokens"] == [3, 4] and r["prompt_tokens"] == 11


def test_a_reply_without_token_ids_is_refused_rather_than_recounted(monkeypatch):
    ep, _ = _endpoint(monkeypatch, [{"index": 0, "text": "foo"}])
    with pytest.raises(E.EndpointError, match="no token ids"):
        ep.complete("prompt", max_tokens=4)
