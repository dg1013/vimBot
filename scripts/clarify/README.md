# Does asking a clarifying question help?

Some instructions cannot be answered from their words alone. "Rename the
variable to something shorter" does not say what the new name is. This folder
lets the model answer with one question instead of a command, has a simulated
user reply, and measures whether the final command is right more often.

Part of [vimBot](../../README.md). Every later experiment on asking builds on
this folder's protocol and simulated user, and the rule that is served today
came out of it.

## The result, with its conditions

Allowed one question when its own sampled answers disagree, the served 4B solved
**59.7%** of the 429 test tasks (256), against **54.3%** (233) for one direct
answer (35 gained, 12 lost, p = 0.001).

| Condition | What it was |
|---|---|
| How often it asked | On 172 of the 429 test tasks, about 40% |
| Who replied | A simulated user: a second model that is shown the intended result. No people answered |
| When the threshold was set | On validation, and written down before any test sample was drawn |
| How many times it ran | Once, on one draw of samples. A later run with new samples read 58.6% on the test set, and +3.4 points over 724 held-out rows (95% interval +1.4 to +5.5) |

**What the neutral-reply control showed.** The same rule was scored with a reply
that carries no information: "Please just go with the instruction as written."

| On the 429 test tasks | Solved |
|---|---|
| One direct answer | 233 (54.3%) |
| The rule, neutral reply | 245 (57.1%) |
| The rule, simulated reply | 256 (59.7%) |

- About half of the gain, 2.8 of 5.4 points, remains when the reply says
  nothing. That part is the value of a **second attempt** on the tasks where the
  model's samples disagreed.
- The other part, 2.6 points, is what the reply's content adds. On this test set
  it is not statistically significant by itself (24 gained, 13 lost, p = 0.10).
- On the fine-tuned 27B the same rule read 70.0% against 67.8%, and there the
  simulated reply did no better than the neutral one (−1.4 points, 95% interval
  −4.1 to +1.5, asking on every row).

So the rule is best read as a way to find the requests worth a second try, with
a reply that helps the small model somewhat. How it would do with real people
answering was not measured.

## The protocol

In the literature this is selective clarification: CLAM (Kuhn et al., 2022) and
Clarify When Necessary (Zhang and Choi, 2023) for questions, and ClarifyGPT
(Mu et al., 2023) for code.

The system prompt is the project's fixed prompt plus one clause, and the answer
grammar gains one form. [`src/prompt.py`](../../src/prompt.py) stays the only
copy of the base prompt: `protocol.py` imports it and adds to it.

```
system:    <the fixed system text>
           If the instruction can be read in more than one way that would
           leave the buffer different, or leaves out something the edit
           needs, you may instead output one line "ask: <question>" with a
           single short clarifying question. The user will answer it, and
           then you must give the command.
user:      <the fixed user turn: instruction, cursor, buffer>
assistant: ask: <question>            or a command, which ends the dialogue
user:      <the reply>
assistant: ex: <command>  or  keys: <keystrokes>
```

A second question is a format failure. A made-up example:

```
user:      Instruction: rename the variable count to something shorter
assistant: ask: What should the new name be?
user:      Call it n.
assistant: ex: %s/\<count\>/n/g
```

## The simulated user

`simulate.py` plays the person who wrote the instruction. It is the 9B model,
and it sees the instruction, the text before, the text it wants after, and the
exact changes between them. It never sees the reference command, because a real
user knows the result they want and not the keystrokes. Its rules are to answer
only what was asked, to talk about the text and never about Vim, and to say "it
doesn't matter" when the wanted result does not settle the question.

The simulator is a measuring instrument, so it was checked before use and
again on each run:

- **Tuned by hand.** Replies to 50 questions were judged against an answer key.
  The first version gave 9 wrong replies. The version used gives 3: it reasons
  for up to 1,024 tokens first, and sees the changes down to the column.
- **Audited on fresh samples.** From the three runs below, 1 of 29, 0 of 26 and
  3 of 28 randomly drawn replies were wrong.
- **Screened for leaks.** A simulator that knows the answer could hand it over.
  Each reply is screened for Vim notation, command text and pasted result
  lines. The screen flagged 0 of 422, 0 of 545 and 2 of 429 replies, and the
  report reads the headline again without them.

## Every case is measured both ways

For each case one run records the answer without asking, the model's
probability of asking, the question it writes when made to ask, the answer
after the neutral reply, and the answer after the simulated reply.

Both outcomes then exist for every case, so any rule for *when* to ask can be
scored afterwards without generating anything new (`policies.py`). That is how
the rule above and its neutral-reply control were scored.

## Asking on every request

Before the rule, the first question was simply whether asking helps at all. The
served 4B, made to ask every time:

| Cases | Single answer | Asks, neutral reply | Asks, simulated reply |
|---|---|---|---|
| 422 hard training cases: 272 whose instruction leaves something out or can be read two ways, and 150 fair ones as a control | 24.2% | 21.3% | 32.9% (p < 0.001) |
| Validation, 545 | 51.9% | 51.7% | 50.6% |
| Test, 429 | 54.3% | 56.2% | 58.5% (p = 0.06) |

- **A question pays where the words leave something out.** On the first set the
  reply's information is worth 11.6 points.
- **Asking every time does little on held-out data,** where the instructions
  had already been reviewed for exactly this defect.
- **The model does not know when to ask.** Left to choose, it almost never
  asks, and its probability of asking ranks the cases a question would fix no
  better than chance.
- **Timing is where the gain is.** Asking only where it turns a wrong answer
  right would reach 65.3% on test while asking on 10% of requests. That is an
  upper bound, since it uses the answer key to decide.
- **The information is there to be read.** A linear probe on the model's hidden
  state separates instructions that leave something out from fair ones at an
  AUROC of 0.91 (`probe_ask.py`).

What followed: training the decision to ask did not work
([`../ask_sft/`](../ask_sft), [`../ask_grpo/`](../ask_grpo)). Asking when the
model's own sampled answers disagree did
([`../readings/`](../readings) scores that rule, and [`../serve/`](../serve)
serves it).

## Files

| File | What it does |
|---|---|
| `protocol.py` | The prompt clause, the grammar, the turns, the simulator's rules and the leak screen |
| `dialogue.py` | The model's turns: everything that needs no reply first, then the answer after each reply |
| `simulate.py` | The simulated user |
| `score.py` | Runs every answer in the sandbox and writes the outcomes side by side |
| `policies.py` | Scores any rule for when to ask from those outcomes |
| `report.py` | The report: does asking help, is it the information or the extra turn, does the model know when, is the simulator leaking |
| `transcripts.py` | Every prompt and every action of a run, case by case, for reading by hand |
| `audit_sample.py` | Draws a seeded sample of replies for a person to judge |
| `make_diag_cases.py` | Builds the set of hard training cases |
| `paired_wording.py` | Can a question stand in for a better-written instruction? The same edits under a vague and a fixed wording |
| `probe_ask.py` | The linear probe on the hidden state |
| `run.sh` | The whole experiment, resumable, with a pause file |
| `test_clarify.py` | The tests |

## Run it

This needs a GPU, a dataset in the project's case format and a trained adapter.
Neither the dataset nor the adapter is published. The case files and checkpoints
it expects are named at the top of `run.sh`.

```bash
RUN=runs/clarify bash scripts/clarify/run.sh
```

Every stage skips the rows already on disk, so the same command continues after
a pause (`touch $RUN/STOP`) or a crash.

## Tests

```bash
python3 scripts/run_tests.py scripts/clarify
```

No GPU and no dataset. They cover the protocol, what the simulator is shown,
the leak screen, the policy arithmetic against brute force, scoring through the
real sandbox, and the report on a synthetic run.
