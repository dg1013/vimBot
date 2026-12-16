# Serving: the endpoint, the clarifying question, the tool server

This folder turns a trained adapter into something another program can call. It
merges the adapter into the base model, serves the result with
[vLLM](https://github.com/vllm-project/vllm), and wraps it in a Model Context
Protocol (MCP) server with two tools. It also holds the checks that the served
model is the model that was evaluated, and the measurement of what a request
costs in time.

Part of [vimBot](../../README.md). The server only ever returns a command or a
question. It never applies a command to the caller's text: the caller decides
whether to run what comes back.

## What one request does

```mermaid
flowchart LR
    A["Instruction, text<br/>and cursor"] --> B["One greedy answer and<br/>8 sampled answers"]
    B --> C["The sandbox runs each<br/>distinct sample on a copy"]
    C --> D{"Do 6 or more of the 8<br/>give the same result?"}
    D -- yes --> E["Return the<br/>greedy answer"]
    D -- no --> F["Return one<br/>clarifying question"]
    F --> G["The user's reply"]
    G --> H["Return the command"]
```

1. The model gives its usual single answer and, in the same round of requests,
   eight more sampled at temperature 1.
2. The sandbox runs each distinct sample on a **copy** of the text, through the
   same code that evaluation uses. The text the caller sent is never changed,
   and the results of those runs are not returned as edits.
3. If the most common *result* is shared by five or fewer of the eight, the
   server returns a question written by the model. A sample that fails or changes
   nothing counts against agreement. Otherwise the server returns the single
   answer.
4. After a question, a second call returns the command. There is one question
   at most.

The sandbox decides only whether to ask. It never picks the answer. The code
calls this rule the execution boundary. The command that is returned is not
executed at all: it is checked by the scope screen, the static check that refuses
shell commands and file writes, and handed back.

## Why it asks this way

On the 429-task test set the served 4B solves 54.3% with its single answer and
59.7% with this rule (35 tasks gained, 12 lost, p = 0.001), asking on 40% of
requests. Three conditions belong beside that number:

- The threshold was chosen on validation and written down before any test
  sample was drawn.
- The replies came from a simulated user, a second model standing in for a
  person (see [`../clarify/`](../clarify)). No people answered.
- With a reply that carries no information, the same rule solves 57.1%. About
  half of the gain is a second attempt on the tasks where the samples disagreed.

Fewer samples cost less and keep most of the gain. With four samples the rule
reaches 58.7%, about 80% of the gain at eight.

## The two tools and what they return

`vimBot_translate(instruction, buffer, cursor_line=1, cursor_col=1)` and
`vimBot_reply(dialogue_id, reply)` both return an object with a `type`:

| `type` | Main fields | Meaning |
|---|---|---|
| `command` | `mode`, `command`, `paste` | The answer. `mode` is `ex` or `keys`. `paste` is the same command as one line that can be pasted into Vim |
| `question` | `question`, `dialogue_id` | Only from `vimBot_translate`: the model is unsure. Put the question to the user, then call `vimBot_reply` with the id and the answer |
| `refused` | `reason` | The model's answer was outside the editing scope, such as a shell command or a file write. Its text is withheld |
| `error` | `message` | Nothing usable came back. The cases are listed below |

The `error` cases:

- **The model's answer did not parse.** It did not fit the answer format. The
  raw text is included as `completion`.
- **The text is too long for the model.** The request would not fit the served
  context (2,048 tokens for the 4B, the answer included), so nothing is sent. On
  `vimBot_reply` the same check counts the reply, and the question stays open
  for a shorter one.
- **The model endpoint did not answer.** It is not running, or it refused the
  request. The message names the address and the reason.
- **Unknown or expired dialogue.** `vimBot_reply` was called with an id that was
  never issued, was already answered, or is more than an hour old. Call
  `vimBot_translate` again.
- **The dialogue is already being answered.** Two replies to one question
  arrived at once.

A dialogue closes once its reply has produced an answer. If the reply fails on
the model's side, the same reply can be sent again. Results also carry their
timings and token counts, and a translate result carries the evidence the rule
used: the samples and what each one did.

Any MCP client can call the two tools. The Neovim plugin in
[`../nvim/`](../nvim) is one: it sends the open buffer and the cursor, and puts
the answer on the command line for the user to run.

## Files

| File | What it does |
|---|---|
| `merge_adapter.py` | Merges a LoRA adapter into its base model and saves weights vLLM can load. It compares one greedy answer before and after the merge, and writes its marker file last, so a half-finished merge is never served |
| `serve.sh` | Starts vLLM's OpenAI-compatible endpoint on `127.0.0.1:8011` |
| `pidfile.sh` | Stops an endpoint safely: it signals only the process that was started, even after a crash or a reused process id |
| `endpoint.py` | The client. It renders every prompt exactly as the evaluation code does and sends it as raw text, so a served prompt is token-identical to a measured one |
| `roundtrip.py` | The request described above |
| `mcp_server.py` | The MCP server, over standard input and output |
| `parity.py` | Does the served model answer as the evaluated one did? Every validation row, compared one by one |
| `timing.py` | Latency of the single answer and of the round trip at 2, 4 and 8 samples, one request at a time |
| `k_sweep.py` | How much of the rule's gain survives with fewer samples, computed from stored samples |
| `test_*.py` | The tests. A scripted endpoint stands in for the model, and the sandbox is the real one |

## Run it

This needs a GPU, the packages in
[`requirements-train.txt`](../../requirements-train.txt) and a trained adapter,
which is not published. The shell launcher calls `conda run -n vimBot`, so it
expects a conda environment of that name.

**1. Merge the adapter.** Once per adapter.

```bash
python3 scripts/serve/merge_adapter.py --adapter runs/qwen3.5-4b-grpo/best --out runs/serve/qwen3.5-4b-served --probe-case val.jsonl
```

**2. Start the endpoint.** `serve.sh` runs vLLM in the foreground, so it
occupies this terminal until you stop it.

```bash
bash scripts/serve/serve.sh
```

**3. Wait until it is ready.** From a second terminal, this lists the served
model once the endpoint is up:

```bash
curl -s http://127.0.0.1:8011/v1/models
```

**4. Start the tool server through its client.** The server speaks MCP over
standard input and output, so the client starts it. An MCP client such as
Claude Code or Claude Desktop does that from an entry like this one:

```json
{"mcpServers": {"vimbot": {"command": "python3",
  "args": ["/path/to/vimBot/scripts/serve/mcp_server.py", "--endpoint", "http://127.0.0.1:8011"]}}}
```

To try it by hand instead, run it from the second terminal, after step 3. It
waits for MCP messages on standard input and logs to standard error:

```bash
python3 scripts/serve/mcp_server.py --endpoint http://127.0.0.1:8011
```

## Measured

One RTX 3090, vLLM 0.27.1, validation rows.

- **The served model is the evaluated one.** Through vLLM the merged model gives
  the identical completion on 498 of 545 rows (91.4%) and solves 51.0% against
  51.9% (1 row gained, 6 lost, p = 0.13).
- **Latency, one request at a time** (200 rows, medians):

  | | First response | When it answers | When it asks | The command after a reply |
  |---|---|---|---|---|
  | Single answer alone | 0.22 s | | | |
  | Round trip, 4 samples | 0.43 s | 0.32 s | 0.66 s | 0.25 s |
  | Round trip, 8 samples | 0.54 s | 0.40 s | 0.75 s | 0.24 s |

  The sandbox check takes 11 to 14 ms of that, and writing the question about
  0.28 s. The main README's 0.17 s for the single answer comes from a later run
  that timed three systems together.

## Three things vLLM needed

vLLM 0.27.1 refused to start three times with this model. Each fix is in the
code.

1. **Tensor names.** Transformers saves the merged text model under the
   multimodal checkpoint's tensor names, and vLLM's class for the text-only
   model expects others. `merge_adapter.py` renames the tensors after saving and
   leaves their values alone. `--rename-only` repairs an older merge.
2. **No CUDA compiler.** vLLM compiles one of its sampling kernels at startup,
   which needs `nvcc`. `serve.sh` switches that kernel off, and PyTorch's
   sampler draws from the same distribution.
3. **Sequence states.** Qwen3.5's linear-attention layers keep one state per
   running sequence, and vLLM's default of 256 sequences did not fit beside the
   model at this share of the card. The registry entry caps them at 128. One
   round trip needs 9.

## Tests

```bash
python3 scripts/run_tests.py scripts/serve
```

No GPU and no dataset. The tests cover the prompt rendering, the rule on real
executions (agreement answers, disagreement asks, failed samples count against
agreement), the reply and its expiry, refusal of out-of-scope commands, the two
typed errors for a text that is too long and an endpoint that does not answer,
the merge marker and the safe stop. Tests that need the training packages skip
without them, and one downloads the model's tokenizer.
