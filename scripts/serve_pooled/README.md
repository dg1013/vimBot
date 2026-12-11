# Serving the pooled pick on one card

The best system built from the two smaller models has three parts: a few
sampled answers from the served 4B, as many from a fine-tuned 9B, and a
reranker that scores every distinct candidate and returns the best one. This
folder serves that system through [vLLM](https://github.com/vllm-project/vllm)
on a single 24 GB card, measures what it costs, and settles how many samples it
should draw.

Part of [vimBot](../../README.md). The reranker comes from
[`../reranker/`](../reranker). It reads text and runs nothing, so no command is
executed to choose the answer.

## How it is served

Two vLLM endpoints run side by side on the one card.

| Endpoint | Holds |
|---|---|
| `:8011` | The 4B with its adapter merged, and the reranker as a second adapter on the same weights |
| `:8012` | The 9B, quantized to 4 bits as it loads, with its trained adapter applied at run time. That is the base it was trained on |

One request (`pooled.py`):

1. Samples are drawn from both models at once, at temperature 1.
2. Each is parsed by the answer grammar, and duplicates are merged across the
   two models.
3. Every distinct candidate is scored by the reranker in one batched request.
   The request is restricted to the two answer tokens, and the score is
   logit(yes) − logit(no).
4. The highest score wins.

## Results from this folder's run (October 2026)

Every validation and test task went through the endpoints once with 128 samples
per model. The pick at k uses k of each model's samples, averaged over 20
random draws. GPU-seconds per request is the mean latency of 30 validation
requests at that sample count, one at a time.

| Samples per model | Validation (545) | Test (429) | A correct sample exists (test) | GPU-seconds per request |
|---|---|---|---|---|
| 1 | 56.3% | 61.7% | 66.1% | 0.51 |
| 4 | 59.6% | **65.9%** | 76.9% | 0.86 |
| 8 | 59.6% | 65.8% | 79.9% | 1.21 |
| 32 | 58.6% | 65.3% | 84.8% | 3.87 |
| 128 | 57.1% | 63.2% | 88.8% | 14.27 |

"A correct sample exists" is an upper bound: what a perfect reranker would score
on those candidates.

### Why four samples per model

- **Four do as well as eight.** The paired difference is +0.0 points on the test
  set (95% interval −0.9 to +1.0) and +0.1 on validation (−0.7 to +0.9).
- **Four cost 29% less GPU time** per request than eight: 0.86 against 1.21
  seconds.
- **One is too few.** It reads 4.1 points lower than eight on the test set
  (interval −6.0 to −2.4).
- **More than eight does not help.** At 128 per model a correct command is among
  the candidates for 88.8% of test tasks (89.0% in an earlier sampling run), and
  the pick is no better than at four. The reranker is the limit, not coverage.

So the system is run at four samples per model, and that is the setting the
later comparisons use.

Two models also beat one. One sample from each already solves 61.7% of test
tasks, where either model's single sample solves 52.7% or 52.8%.

## Which run produced each cost figure

Costs are estimates of GPU time per solved task, at an assumed $0.30 per
GPU-hour. Three runs timed this system, and their figures should not be mixed.

| Run | Setting timed | Requests timed | GPU-seconds per request | Per 1,000 solved |
|---|---|---|---|---|
| 2026-10-19, first measurement (`measure.py`) | 8 per model | validation requests, one at a time | 1.27 | $0.174 at 60.6% on validation |
| 2026-10-21, this folder's sweep (table above) | 1 to 128 per model | 30 validation requests per setting | 0.86 at four, 1.21 at eight | $0.108 at four and $0.154 at eight, at the test accuracies above |
| 2026-11-06, the comparison with the 27B | 4 per model | 100 validation requests | 1.18 (median latency 1.00 s) | $0.149 at 65.9% on test |

The November figure is the one in the main README, because that run timed the
4B, this system and the fine-tuned 27B together
([`../serve27b/`](../serve27b)). It read this system slower than the October
sweep did, on more requests. In that comparison the 27B's single answer matches
this system's accuracy for about a third of the cost.

## Fitting two models on 24 GB

- Both endpoints and the desktop come to about 23.2 of the card's 24 GB.
- Under WSL2 a card that is over-filled does not fail. It pages GPU memory to
  system memory and everything slows about tenfold, so the settings leave
  headroom.
- vLLM sizes its cache from the free memory it sees, which counts the other
  endpoint's share. The cache is therefore set in bytes.
- The scoring request needs `--logprobs-mode processed_logits`, so that it
  returns the logits after the restriction to the two answer tokens.

## Files

| File | What it does |
|---|---|
| `make_text_9b.py` | Saves the 9B's text-only weights with the tensor names vLLM expects |
| `serve_pooled.sh` | Starts and stops the two endpoints. The memory settings are explained in its header |
| `pooled.py` | One request: sample both models, merge, score, pick |
| `check.py` | Checks the endpoints against the recorded runs: reranker scores and single answers |
| `measure.py` | Accuracy as served, latency one request at a time, throughput at 1, 8 and 32 concurrent requests, cost per solved task |
| `pick_at_k.py` | The pick at 1 to 128 samples per model from stored samples, with served latency per k |
| `served_at_k.py` | Every validation and test task through the endpoints at 128 samples per model. Resumable |
| `followups.py` | The cost of the other served systems, the two turns of a clarifying question, and unequal sample counts for the two models |
| `breakdown.py` | Where the pick gains and loses, by difficulty tier and category |
| `run_at_k.sh` | The driver. It starts only on an idle card, restarts an endpoint that dies, and stops both at the end |
| `test_*.py` | The tests |

The code calls the reranker the verifier.

## Run it

This needs a GPU, both trained adapters, the reranker and the merged 4B from
[`../serve/`](../serve). None of those are published.

```bash
python3 scripts/serve_pooled/make_text_9b.py --out runs/serve/qwen3.5-9b-text
bash scripts/serve_pooled/serve_pooled.sh start
python3 scripts/serve_pooled/check.py --n 40
python3 scripts/serve_pooled/measure.py --out runs/serve_pooled
bash scripts/serve_pooled/serve_pooled.sh stop
```

`serve_pooled.sh start` returns once both endpoints answer, so these can run in
one terminal.

## Tests

```bash
python3 scripts/run_tests.py scripts/serve_pooled
```

No GPU and no endpoints.
