#!/usr/bin/env python3
"""A stand-in for the tool server, for the plugin's tests.

It speaks the same wire format (JSON-RPC 2.0, one message per line on standard input
and output: the Model Context Protocol's stdio transport) and answers every tools/call
from a script, so the plugin can be tested with no model, no sandbox and no packages.

    python fake_server.py <script.json> <log.jsonl>

script.json holds {"results": [...]}: one entry per tools/call, in order. An entry is
the object a tool returns, or one of

    {"__fault__": "text"}     the call fails inside the server (an isError result)
    {"__exit__": 3}           the process exits with that code and no answer
    {"__silent__": true}      no answer at all
    {"__raw__": "text"}       that line is written as it is

and any entry may hold "__delay_s__", seconds to wait before answering. At the top
level, "startup_s" delays the handshake and "startup_exit" exits before it with that
code. Every message received is appended to log.jsonl, one per line. A server started
again on the same log goes on with the entries its earlier run did not reach.
"""
import json
import os
import sys
import time


def main(argv):
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8")
    with open(argv[1], encoding="utf-8") as f:
        script = json.load(f)
    answered = 0
    if os.path.exists(argv[2]):
        with open(argv[2], encoding="utf-8") as f:
            answered = sum(1 for line in f if json.loads(line).get("method") == "tools/call")
    results = list(script.get("results", []))[answered:]
    if "startup_exit" in script:
        print("fake server: told not to start", file=sys.stderr, flush=True)
        return int(script["startup_exit"])

    def say(obj):
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

    with open(argv[2], "a", encoding="utf-8") as log:
        for line in sys.stdin:
            if not line.strip():
                continue
            msg = json.loads(line)
            log.write(json.dumps(msg) + "\n")
            log.flush()
            method, mid = msg.get("method"), msg.get("id")
            if method == "initialize":
                time.sleep(script.get("startup_s", 0))
                say({"jsonrpc": "2.0", "id": mid, "result": {
                    "protocolVersion": msg["params"]["protocolVersion"],
                    "capabilities": {"tools": {}}, "serverInfo": {"name": "fake", "version": "0"}}})
            elif method == "tools/call":
                entry = dict(results.pop(0)) if results else {
                    "type": "error", "message": "the script has no more answers"}
                time.sleep(entry.pop("__delay_s__", 0))
                if "__exit__" in entry:
                    print("fake server: told to stop", file=sys.stderr, flush=True)
                    return int(entry["__exit__"])
                if "__silent__" in entry:
                    continue
                if "__raw__" in entry:
                    sys.stdout.write(entry["__raw__"] + "\n")
                    sys.stdout.flush()
                elif "__fault__" in entry:
                    say({"jsonrpc": "2.0", "id": mid, "result": {
                        "content": [{"type": "text", "text": entry["__fault__"]}], "isError": True}})
                else:
                    say({"jsonrpc": "2.0", "id": mid, "result": {
                        "content": [{"type": "text", "text": json.dumps(entry)}],
                        "structuredContent": entry, "isError": False}})
            elif mid is not None:
                say({"jsonrpc": "2.0", "id": mid,
                     "error": {"code": -32601, "message": "method not found"}})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
