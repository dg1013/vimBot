# The fine-tuned 27B, served and compared

Which system should run on one 24 GB card: a single answer from the fine-tuned
27B, or the pooled system, which samples two smaller models and lets a reranker
pick? This folder serves the 27B through
[vLLM](https://github.com/vllm-project/vllm), times both on the same day, and
also asks whether adding the 27B to the pool helps.

Part of [vimBot](../../README.md). The 27B is trained in
[`../qlora27b/`](../qlora27b), and the pooled system is described in
[`../serve_pooled/`](../serve_pooled).

## The comparison

Accuracy is on the 429-task test set. All three systems were timed in one run on
2026-11-06, on one RTX 3090 with vLLM 0.27.1.

| System | Tasks solved | Median latency | Tokens generated per request | GPU-seconds per solved task | Estimated GPU cost per 1,000 solved |
|---|---|---|---|---|---|
| The served 4B, one answer | 54.3% | 0.17 s | 13 | 0.08 | $0.007 |
| Pooled: 4 samples each from the 4B and the 9B, a reranker picks | 65.9% | 1.00 s | 91 | 1.79 | $0.149 |
| **The fine-tuned 27B, one answer** | **67.8%** | 0.63 s | 14 | 0.59 | $0.050 |

What the comparison says:

- **Accuracy: inconclusive between the 27B and the pool.** The 27B reads 2.6
  points higher over the 724 held-out rows (the 295 validation rows that chose
  nothing, plus the test set), with a 95% interval of −0.7 to +5.7. That
  interval includes zero, so the run cannot say one is more accurate.
- **Cost: the pool is the more expensive of the two on either footing.** It
  costs about 3 times as much GPU time per solved task in the table, and about
  1.6 times as much when both handle one request at a time (next section).
- **Parts.** The 27B is one model behind one endpoint. The pool is two models, a
  reranker and two endpoints that must fit on the card together.
- **Against the 4B's single answer,** the 27B solves 13.5 more points for about
  7 times the GPU time per solved task.

By the rule written down before the run, the 27B's single answer is the better
of the two systems to deploy on one card.

## How the cost figures were made

They are estimates of GPU time, turned into dollars at an assumed $0.30 per
GPU-hour. That rate is stated, not quoted from a provider.

- **The batching rule.** A system that gives one answer per request can serve
  several requests at once, so its GPU time per request is taken at the best
  throughput measured at 1, 8 or 32 concurrent requests. For both single-answer
  systems that was 8. One request to the pool already fills the card, so the
  pool is counted one request at a time, at its mean latency.
- **Why it matters.** That rule is where "3 times" comes from. Served one
  request at a time, the 27B takes a mean 0.75 s, which is 1.11 GPU-seconds per
  solved task, and the pool then costs about 1.6 times as much.
- **The timing requests are lighter than average.** Every timing uses the head
  of the validation file, where answers average 11.5 tokens against 16.6
  overall. The 27B and the pool were timed on nearly the same requests, so the
  comparison between them is like for like, but the absolute figures are low.
  Over every validation and test row at 8 concurrent, the 27B's rate comes to
  about $0.066 per 1,000 solved.
- **Throughput.** The 27B does not batch well on this card: 1.8 requests a
  second one at a time, 2.5 at eight concurrent requests and no more at 32. The
  4B reaches 22 a second.

## A separate estimate: all three models pooled

Adding the 27B's answer to the pool reads 68.7% on the test set. This figure is
of a different kind from the rows above, for two reasons.

- **It was not measured whole.** The 27B's endpoint takes 22.7 GB of the card
  alone, and the endpoint that carries the reranker needs about 8 more. So the
  27B's answers were drawn first and the reranker scored them once the card was
  back with the smaller models. Its cost, about $0.23 per 1,000 solved, is the
  sum of the measured parts, and its latency would need two cards.
- **It adds nothing measurable to the 27B alone:** +0.4 points, 95% interval
  −2.4 to +3.4. It does beat the two-model pool: +3.0, interval +1.7 to +4.4.

## Is the served model the measured one?

Before any timing, the served answers are compared with the ones recorded when
the model was evaluated through the training library. They are identical on 507
of 545 validation rows and 414 of 429 test rows. The scores agree: 62.0% against
61.8% on validation, and 67.8% against 67.6% on test (291 tasks against 290).
The driver stops if that check fails.

`check27b.py` then recomputes the report's headline numbers from the raw files
with separate code, and the rates must match exactly.

## Notes for anyone serving a model this size

- **The weights are copied one shard at a time.** In 16-bit form the model is
  52 GB, more than the machine's 45 GB of memory.
- **Sampling is slow.** vLLM's cache for this architecture comes in large pages,
  so only about four sequences run at once, and each sample repeats its prompt.
  A sample costs about 0.37 s.
- **The driver shares the card.** It starts only on an idle card, and if its
  pace falls threefold it stops its endpoints, waits and resumes.

## Files

| File | What it does |
|---|---|
| `make_text_27b.py` | Saves the 27B's text-only weights for vLLM, shard by shard |
| `serve27b.sh` | Starts and stops the endpoint: the weights quantized to 4 bits as they load, with the trained adapter applied at run time |
| `pass27b.py` | The stages, each resumable: timing of the pooled system, the parity gate, the 27B's timing, its single answers, its samples, the reranker's scores, the judging |
| `pool27b.py` | The report |
| `posthoc27b.py` | Readings added after the numbers were seen, labeled as such |
| `check27b.py` | Recomputes the headline numbers with separate code |
| `run.sh` | The whole sequence. It restarts an endpoint that dies and always stops them at the end |
| `test_serve27b.py` | The tests |

The code calls the reranker the verifier.

## Run it

This needs a GPU with 24 GB, the trained adapters for all three models and the
reranker, and the endpoints of [`../serve_pooled/`](../serve_pooled). None of
those are published. The paths are set at the top of the driver.

```bash
python3 scripts/serve27b/make_text_27b.py --out runs/serve/qwen3.5-27b-text
bash scripts/serve27b/run.sh
```

## Tests

```bash
python3 scripts/run_tests.py scripts/serve27b
```

No GPU and no endpoints.
