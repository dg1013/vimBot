# Retrieved examples in the prompt, against fine-tuning

Before each request, find the most similar training examples and put them in
the prompt. How much of the gap between the model as released and the
fine-tuned model does that close, with no training at all, and at what cost in
tokens?

Part of [vimBot](../../README.md).

## Results

Qwen3.5-4B on the 429-task test set, one greedy answer per task. Examples are
retrieved with BM25, a keyword-overlap ranking, over the training
instructions.

**The main comparison: five retrieved examples beside five random ones.** The
random row is the control. It has the same number of examples and nearly the
same prompt length, so the difference between the two rows is what *choosing*
the examples is worth.

| Model as released, with | Tasks solved | Prompt tokens |
|---|---|---|
| no examples | 59 (13.8%) | 126 |
| **5 random examples (the control)** | **43 (10.0%)** | 541 |
| **5 retrieved examples** | **146 (34.0%)** | 569 |

Retrieved beats random by 24 points (130 tasks gained, 27 lost, p < 0.001).
Random examples are no better than none.

**More or fewer examples, and the fine-tuned model:**

| Model | Examples in the prompt | Tasks solved | Prompt tokens |
|---|---|---|---|
| As released | the nearest 1 | 19.6% | 216 |
| | the nearest 3 | 27.7% | 393 |
| | the nearest 5 | 34.0% | 569 |
| | the nearest 8 | 37.8% | 830 |
| Fine-tuned (the served 4B) | none | 54.3% | 126 |
| | the nearest 5 | 52.4% | 569 |

- **Retrieval closes half the gap.** Five examples recover 50% of the distance
  from the model as released to the fine-tuned one (95% interval 39% to 61%),
  and eight recover 59% (48% to 71%), for 4.5 and 6.6 times the prompt.
- **It is not a substitute for training.** The fine-tuned model with no examples
  is 20 points above the released model with five (p < 0.001).
- **It adds nothing measurable on top of training.** Given five examples, the
  fine-tuned model reads 1.9 points lower, which is inconclusive (p = 0.50). It
  never saw examples in its prompt during training.

The primary comparison (retrieved against random at five examples) and the
others were fixed in writing before any arm ran.

## Where the gain comes from: 54 tasks and the other 375

For 54 of the 429 test tasks, the five retrieved examples include one whose
command has the same shape as the answer up to its literals, for instance the
same deletion with another word. That is not the answer, but it is the strongest
kind of help. The results split sharply on it:

| Test tasks | Count | Released, no examples | Released, 5 random | Released, 5 retrieved | Fine-tuned, no examples |
|---|---|---|---|---|---|
| A same-shape command is among the five retrieved | 54 | 9.3% | 9.3% | 87.0% | 90.7% |
| None is | 375 | 14.4% | 10.1% | 26.4% | 49.1% |

- On the 54, retrieval nearly matches fine-tuning.
- On the other 375, retrieval still helps: 14.4% to 26.4%, which is 12 points
  (p < 0.001). But it closes only about a third of the gap to the fine-tuned
  model there (35%, interval 21% to 48%).
- So about half of the headline gain, 42 of the 87 tasks gained, comes from an
  eighth of the test set. Fine-tuning learns from the same training rows and
  does not depend on such a neighbor being present.

## Leakage

A retrieval experiment can leak the answer, so this was checked directly.

- The index holds the training set only.
- The dataset's splits are dealt so that no duplicate, near-duplicate, text
  template or reference command sits on two sides. The planner also refuses any
  candidate that shares one of those keys with the query, and counts the
  refusals: none.
- No test task's reference command appears in the training set. The same-shape
  neighbors above are the closest thing to it, and they are reported, not
  removed.

## A gate on similarity

`gate.py` retrieves only when the nearest example is similar enough and answers
without examples otherwise. Every task already has an answer from each arm, so
a gate is scored without generating anything new. The threshold is chosen on
validation and read once on test.

It keeps 91 to 93% of the gain for 17 to 19% fewer prompt tokens. The rule fixed
beforehand asked for 80% of the gain at 60% of the tokens or fewer. The first
half holds and the second does not, so it is reported as a trade-off and not as
a result that worked.

## How it is built

- **One generation path.** The arms run through the same function as every
  other row of the results table
  ([`../baseline.py`](../baseline.py)), with the examples supplied per task.
- **BM25 in the standard library.** Parameters k1 = 1.5 and b = 0.75, over
  lower-cased runs of letters and digits in the instruction.
- **Order and budget.** Examples go least similar first, so the nearest sits
  next to the query. A prompt that would overflow drops its least similar
  example, and the number actually used is recorded.
- **A reproducible control.** The random examples are drawn per task from a
  seed and the task's id, so they do not depend on row order.

## Files

| File | What it does |
|---|---|
| `retrieval.py` | `plan` chooses the examples for every task and arm. `report` writes the tables and paired tests. Both run on the processor |
| `run_arms.py` | Runs several arms with one model load. A finished arm is skipped, so the same command resumes |
| `gate.py` | The similarity gate, scored from the recorded answers |
| `run_retrieval.sh` | Plans, arms and report in order |
| `test_retrieval.py`, `test_gate.py` | The tests |

## Run it

This needs a GPU and a dataset in the project's case format, which is not
published. The paths are set at the top of the driver. `LIMIT=4` with another
`RUN` folder is a quick trial.

```bash
bash scripts/retrieval/run_retrieval.sh
```

## Tests

```bash
python3 scripts/run_tests.py scripts/retrieval
```

No GPU, no model and no dataset.
