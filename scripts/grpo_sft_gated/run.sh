#!/usr/bin/env bash
# Difficulty-gated GRPO straight from the SFT adapter, against the served two-round chain
#
# The served 4B is SFT -> GRPO run 1 (ungated, one epoch) -> one gated round. This run skips the ungated
# round: one gated round, the served round's own recipe, from the same SFT adapter.
#
# Stages, in this order, each only if named in STEPS:
#   check  GPU: two gated steps on 64 prompts from the SFT adapter, in a throwaway folder
#   ref    GPU: greedy full val, on today's stack, for the SFT start, GRPO run 1 and the served adapter
#   probe  GPU: probe_difficulty.py on the SFT start (8 samples per train prompt) and select_frontier.py's
#               shelves; CPU: scripts/grpo_opd/fuel.py's gate
#   s42    GPU: the gated round from the SFT start at seed 42, with the trainer's defaults and the probe;
#               then its chosen adapter's test v2 row and its 8 samples per val row with the verifier's scores
#   s7     the same at seed 7
#   u42    optional, not in the default STEPS. GPU: the ungated control round (--no-gate) from the SFT
#          start at seed 42: the same budget and start as the gated round, the original sampler
#   u7     optional, the same at seed 7
# report.py (CPU) runs after every stage and works on partial results.
#
# Every GPU stage waits for an idle card, and a stage whose log is quiet for STALL_MIN minutes is
# killed: a round is resumed from its newest complete checkpoint, sampling from the rows on disk, and
# a greedy eval or the verifier's scoring is run again. A finished stage is skipped, so this script can
# be run any number of times. A failed check stops everything; a failed ref or arm does not stop what
# follows.
#
# To pause: bash scripts/grpo_sft_gated/pause.sh (or touch $RUN/PAUSE, or send this driver SIGTERM).
#   a round        finishes its optimizer step, writes a checkpoint and exits (rc 3); nothing is lost
#   the probe and  finish the call in flight and keep their rows
#   sampling
#   a greedy eval  is stopped and run again on resume (about 10 minutes of work)
#   and scoring
# The driver then exits with 6. To resume: bash scripts/grpo_sft_gated/launch.sh, which removes
# $RUN/PAUSE and starts this script again. PAUSE stays until then, so nothing restarts by accident.
#
# Never edit this file while it runs: bash reads it as it goes.
set -uo pipefail
cd "$(dirname "$0")/../.."
RUN=runs/grpo_sft_gated_2026-11-23
STEPS=${STEPS:-"check ref probe s42 s7"}
MODEL=qwen3.5-4b
START=runs/qwen3.5-4b-sft/best                  # SFT round 1: the served chain's own start
GRPO1=runs/qwen3.5-4b-grpo/best                 # the chain's first round: ungated, one epoch, best step 450
SERVED=runs/qwen3.5-4b-grpo-gated/best          # the chain's second round: gated, best step 750; the served 4B
GOLDS=data/splits/train.jsonl
VAL=data/splits/val.jsonl
TEST=data/splits/test.jsonl                     # test v2, 429 rows
PROBE=$RUN/difficulty_probe_sft.jsonl
PROBE_SEED=42                                   # one probe of the one start, for both seeds' rounds
CHECK_PROBE=runs/distill_followup_2026-10-31/difficulty_probe_qwen3.5-4b-distill.jsonl   # the check's gate only
VERIFIER=runs/reranker_2026-10-16/verifier-4b/best        # confirmed 2026-10-16, lambda 0
VERIFIER_INIT=runs/qwen3.5-4b-grpo-gated/best             # the policy that verifier was trained on top of
SAMPLE_SEED=20261123
SAMPLE_CALL=4                                   # prompts per sampling call: val's longest buffers do not
                                                # fit at the probe's 16 (2026-10-09, 2026-11-11)
PY=$HOME/miniconda3/envs/vimBot/bin/python      # direct, so the watchdog's kill reaches it
FREE_MIB=${FREE_MIB:-4500}
FREE_UTIL=${FREE_UTIL:-60}
MAX_WAIT=${MAX_WAIT:-28800}
STALL_MIN=${STALL_MIN:-30}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-3}
POLL=${POLL:-15}                 # seconds between looks at PAUSE and at the stage's log
SLOW_STEP_S=${SLOW_STEP_S:-30}   # the 2026-11 rounds ran at about 17-19 s per step
PAUSED_RC=3                      # the trainer's and probe_difficulty.py's own
FUEL_LOW_RC=5                    # scripts/grpo_opd/fuel.py's
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$RUN"
exec 9> "$RUN/driver.lock"
if ! flock -n 9; then
  echo "$(date -Is) not started: another driver, or a stage it left running, holds $RUN/driver.lock" >> "$RUN/status.txt"
  exit 7
fi
echo $$ > "$RUN/driver.pid"
exec > >(tee -a "$RUN/driver.log") 2>&1
has() { case " $STEPS " in *" $1 "*) return 0 ;; esac; return 1; }
status() { echo "$(date -Is) $*" | tee -a "$RUN/status.txt"; }
paused() { [ -f "$RUN/PAUSE" ]; }
card() { nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }
procs() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -cE '^ *[0-9]+'; }
pct() { $PY -c "import json; d = json.load(open('$1')); print(d['metrics']['exec_match_pct'])" 2>/dev/null; }
rows_in() { if [ -f "$1" ]; then wc -l < "$1"; else echo 0; fi; }
arm_of() { echo "runs/qwen3.5-4b-sft-gated-s$1"; }
ctrl_of() { echo "runs/qwen3.5-4b-sft-ungated-s$1"; }
fuel_ok() { $PY -c "import json, sys; sys.exit(0 if json.load(open('$RUN/fuel.json'))['go'] else 1)" 2>/dev/null; }
trap 'touch "$RUN/PAUSE"; status "signal received: taken as a pause request"' TERM INT

has_checkpoint() {   # <folder>: a COMPLETE checkpoint-<step>/, the trainer's own test (trainer_state.json is written last)
  local d
  for d in "$1"/checkpoint-*/; do
    if [ -f "$d/trainer_state.json" ] && [ -f "$d/adapter_model.safetensors" ]; then return 0; fi
  done
  return 1
}

wait_idle() {   # 12 looks 10 s apart with the card free; a pause request ends the wait
  local ok=0 waited=0 u m p
  while [ "$ok" -lt 12 ]; do
    if paused; then return "$PAUSED_RC"; fi
    IFS=, read -r u m <<< "$(card)"
    p=$(procs)
    if [ "$u" -le "$FREE_UTIL" ] && [ "$p" -eq 0 ] && [ "$m" -le "$FREE_MIB" ]; then ok=$((ok + 1)); else ok=0; fi
    sleep 10
    waited=$((waited + 10))
    if [ $((waited % 600)) -eq 0 ]; then echo "$(date +%T) waiting for an idle card: ${u}%, ${m} MiB, $p processes"; fi
    if [ "$waited" -ge "$MAX_WAIT" ]; then echo "$(date +%T) no idle card in $((MAX_WAIT / 3600)) h; giving up"; return 1; fi
  done
  echo "$(date +%T) card idle: ${u}%, ${m} MiB"
}

watched() {   # <log> <stop file | kill> <cmd...>: run a stage; PAUSE reaches it; a quiet log gets it killed
  local log=$1 stop=$2; shift 2
  local seen asked=0 paced=0 pace age rc
  seen=$(rows_in "$log")
  "$@" >> "$log" 2>&1 9>&- &   # the stage does not hold the driver's lock
  local pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    sleep "$POLL"
    if paused; then
      if [ "$stop" != "kill" ]; then
        touch "$stop"
      elif [ "$asked" -eq 0 ]; then
        asked=1
        status "pause: stopping pid $pid; this stage runs again on resume"
        kill "$pid" 2>/dev/null
      fi
    fi
    if [ "$paced" -eq 0 ] && [ -f "$log" ]; then
      pace=$(tail -n +"$((seen + 1))" "$log" | grep -ao '\[guard\] [0-9.]* s/step.*projected' | tail -1)
      if [ -n "$pace" ]; then
        paced=1
        status "pace: $pace"
        if awk -v s="$(echo "$pace" | awk '{print $2}')" -v lim="$SLOW_STEP_S" 'BEGIN { exit !(s > lim) }'; then
          status "WARNING: slower than ${SLOW_STEP_S} s per step (the 2026-11 rounds ran at about 17-19); the card may be shared or paging"
        fi
      fi
    fi
    if [ -f "$log" ]; then
      age=$(( $(date +%s) - $(stat -c %Y "$log") ))
      if [ "$age" -gt $((STALL_MIN * 60)) ]; then
        status "WATCHDOG: no log activity for $((age / 60)) min, killing pid $pid"
        kill "$pid" 2>/dev/null; sleep 90; kill -9 "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null; return 124
      fi
    fi
  done
  wait "$pid"; rc=$?
  if [ "$asked" -eq 1 ]; then return "$PAUSED_RC"; fi
  return "$rc"
}

check_stage() {   # the round's whole path, small: load the SFT start, gate, roll out, reward, update, eval, full val
  local out=$RUN/check rc
  if [ -f "$out/grpo_val.json" ]; then status "check: passed already"; return 0; fi
  if [ ! -f "$START/adapter_config.json" ]; then status "check: no adapter at $START"; return 1; fi
  rm -rf "$out"                 # a throwaway folder: an unfinished check starts again from nothing
  mkdir -p "$out"
  head -24 "$VAL" > "$out/val24.jsonl"
  status "check: waiting for an idle card"
  wait_idle; rc=$?
  if [ "$rc" -ne 0 ]; then return "$rc"; fi
  status "check: two gated steps from $START"
  watched "$out/train.log" "$out/STOP" $PY scripts/train_grpo_gated.py --model $MODEL --adapter "$START" \
      --run-name grpo-sft-gated-check --out-dir "$out" --val "$out/val24.jsonl" --limit 64 --max-steps 2 \
      --eval-every 2 --eval-subset 8 --print-completions 0 --difficulty "$CHECK_PROBE"
  rc=$?
  if [ -f "$out/grpo_val.json" ]; then status "check: passed"; return 0; fi
  if [ "$rc" -eq "$PAUSED_RC" ]; then return "$PAUSED_RC"; fi
  status "check FAILED (rc $rc); see $out/train.log"; return 1
}

greedy_eval() {   # <out dir> <adapter> <cases> <split> <label>: one greedy pass through baseline.py
  local out=$1 adapter=$2 cases=$3 split=$4 label=$5 attempt=0 rc
  if [ -f "$out/baseline_$split.json" ]; then status "$label: done already ($(pct "$out/baseline_$split.json")%)"; return 0; fi
  if [ ! -f "$adapter/adapter_config.json" ]; then status "$label: no adapter at $adapter"; return 1; fi
  mkdir -p "$out"
  while [ $attempt -lt $MAX_ATTEMPTS ]; do
    attempt=$((attempt + 1))
    status "$label: waiting for an idle card"
    wait_idle; rc=$?
    if [ "$rc" -ne 0 ]; then return "$rc"; fi
    status "$label attempt $attempt: greedy $split from $adapter"
    watched "$out/eval_$split.log" kill $PY scripts/baseline.py --model $MODEL --adapter "$adapter" --cases "$cases" \
        --out-dir "$out" --condition "$label" --run-name "$label"
    rc=$?
    if [ "$rc" -eq 0 ] && [ -f "$out/baseline_$split.json" ]; then
      status "$label: done; $split $(pct "$out/baseline_$split.json")%"; return 0
    fi
    rm -f "$out/baseline_$split.json"   # baseline.py writes it last; without it the pass did not finish
    if [ "$rc" -eq "$PAUSED_RC" ]; then status "$label: paused; it runs again on resume"; return "$PAUSED_RC"; fi
    status "$label attempt $attempt failed (rc $rc)"
  done
  return 1
}

ref_stage() {   # the three adapters that exist already, on today's stack
  local name adapter rc failed=0
  for name in sft grpo1 served; do
    case $name in sft) adapter=$START ;; grpo1) adapter=$GRPO1 ;; served) adapter=$SERVED ;; esac
    greedy_eval "$RUN/ref/$name" "$adapter" "$VAL" val "ref-$name"; rc=$?
    if [ "$rc" -eq "$PAUSED_RC" ]; then return "$PAUSED_RC"; fi
    if [ "$rc" -ne 0 ]; then failed=1; fi
  done
  return "$failed"
}

probe_stage() {   # resumable, complete when every train prompt has a row; then the shelves and the fuel gate
  local stop=$RUN/probe.STOP rows attempt=0 rc
  rows=$(wc -l < "$GOLDS")
  if [ ! -f "$START/adapter_config.json" ]; then status "probe: no adapter at $START"; return 1; fi
  while [ "$(rows_in "$PROBE")" -lt "$rows" ] && [ $attempt -lt $MAX_ATTEMPTS ]; do
    attempt=$((attempt + 1))
    status "probe: waiting for an idle card"
    wait_idle; rc=$?
    if [ "$rc" -ne 0 ]; then return "$rc"; fi
    status "probe attempt $attempt ($(rows_in "$PROBE") of $rows rows so far) on $START"
    rm -f "$stop"
    watched "$RUN/probe.log" "$stop" $PY scripts/probe_difficulty.py --model $MODEL --adapter "$START" \
        --out "$PROBE" --seed "$PROBE_SEED" --stop-file "$stop"
    rc=$?
    status "probe attempt $attempt rc $rc ($(rows_in "$PROBE") rows)"
    if [ "$rc" -eq "$PAUSED_RC" ]; then return "$PAUSED_RC"; fi
  done
  if [ "$(rows_in "$PROBE")" -lt "$rows" ]; then status "probe: incomplete after $attempt attempts"; return 1; fi
  if [ ! -s "$RUN/difficulty_summary.md" ] || [ "$RUN/difficulty_summary.md" -ot "$PROBE" ]; then
    $PY scripts/select_frontier.py --difficulty "$PROBE" --summary "$RUN/difficulty_summary.md" \
        --cliff-out "$RUN/train_cliff.jsonl" >> "$RUN/probe.log" 2>&1 \
      || { status "probe: select_frontier.py failed; see $RUN/probe.log"; return 1; }
  fi
  $PY scripts/grpo_opd/fuel.py "$PROBE" --out "$RUN/fuel.json" >> "$RUN/probe.log" 2>&1
  rc=$?
  if [ "$rc" -eq "$FUEL_LOW_RC" ]; then status "probe: the start is under the fuel floor; no round runs"; return "$rc"; fi
  if [ "$rc" -ne 0 ]; then status "probe: fuel.py failed (rc $rc)"; return 1; fi
  status "probe: done; $(cat "$RUN/fuel.json" 2>/dev/null | tr -d '\n' | tr -s ' '); shelves in $RUN/difficulty_summary.md"
}

grpo_round() {   # <out> <seed> <the gate's flags...>: from the SFT start; resumed, never restarted
  local out=$1 s=$2 attempt=0 rc
  shift 2
  local gate=("$@")
  if [ -f "$out/grpo_val.json" ]; then status "round $(basename "$out"): done already"; return 0; fi
  if [ ! -f "$START/adapter_config.json" ]; then status "round $(basename "$out"): no adapter at $START"; return 1; fi
  mkdir -p "$out"
  while [ $attempt -lt $MAX_ATTEMPTS ]; do
    attempt=$((attempt + 1))
    local resume=()
    if has_checkpoint "$out"; then resume=(--resume); fi
    status "round $(basename "$out"): waiting for an idle card"
    wait_idle; rc=$?
    if [ "$rc" -ne 0 ]; then return "$rc"; fi
    status "round $(basename "$out") attempt $attempt ${resume[*]:-(fresh)}: seed $s from $START, ${gate[*]}"
    watched "$out/train.log" "$out/STOP" $PY scripts/train_grpo_gated.py --model $MODEL --adapter "$START" \
        --run-name "$(basename "$out")" --out-dir "$out" --wandb --print-completions 0 --seed "$s" \
        "${gate[@]}" "${resume[@]}"
    rc=$?
    if [ -f "$out/grpo_val.json" ]; then status "round $(basename "$out"): done; full val $(pct "$out/grpo_val.json")%"; return 0; fi
    if [ "$rc" -eq "$PAUSED_RC" ]; then
      status "round $(basename "$out"): paused with a checkpoint: $(cat "$out/PAUSED" 2>/dev/null | tr -d '\n')"; return "$PAUSED_RC"
    fi
    if grep -q "exceeds --max-hours" "$out/train.log" 2>/dev/null; then
      status "round $(basename "$out"): stopped by its own 12 h projection; not resuming"; return 1
    fi
    status "round $(basename "$out") attempt $attempt failed (rc $rc)"
  done
  return 1
}

sample_eval() {   # <name> <adapter>: 8 samples per val row, then the verifier's score of every distinct one
  local name=$1 adapter=$2 samples=$RUN/samples/$1.jsonl examples=$RUN/examples/$1.jsonl scores=$RUN/scores/$1.jsonl
  local stop=$RUN/samples/$1.STOP rows attempt=0 rc
  rows=$(wc -l < "$VAL")
  if [ ! -f "$adapter/adapter_config.json" ]; then status "eval $name: no adapter at $adapter"; return 1; fi
  mkdir -p "$RUN/samples" "$RUN/examples" "$RUN/scores"
  while [ "$(rows_in "$samples")" -lt "$rows" ] && [ $attempt -lt $MAX_ATTEMPTS ]; do
    attempt=$((attempt + 1))
    status "eval $name: waiting for an idle card"
    wait_idle; rc=$?
    if [ "$rc" -ne 0 ]; then return "$rc"; fi
    status "eval $name: sampling, attempt $attempt ($(rows_in "$samples") of $rows rows so far) from $adapter"
    rm -f "$stop"
    watched "$RUN/samples/$name.log" "$stop" $PY scripts/probe_difficulty.py --model $MODEL --adapter "$adapter" \
        --cases "$VAL" --out "$samples" --seed "$SAMPLE_SEED" --prompts-per-call "$SAMPLE_CALL" --stop-file "$stop"
    rc=$?
    if [ "$rc" -eq "$PAUSED_RC" ]; then status "eval $name: paused with $(rows_in "$samples") of $rows rows on disk"; return "$PAUSED_RC"; fi
  done
  if [ "$(rows_in "$samples")" -lt "$rows" ]; then status "eval $name: sampling incomplete after $attempt attempts"; return 1; fi
  if [ ! -s "$examples" ] || [ "$examples" -ot "$samples" ]; then
    rm -f "$scores"
    $PY scripts/reranker/build_examples.py --cases "$VAL" --probe "$samples" --out "$examples" >> "$RUN/samples/$name.log" 2>&1 \
      || { status "eval $name: build_examples.py failed; see $RUN/samples/$name.log"; return 1; }
  fi
  attempt=0
  while [ "$(rows_in "$scores")" -ne "$(rows_in "$examples")" ] && [ $attempt -lt $MAX_ATTEMPTS ]; do
    attempt=$((attempt + 1))
    status "eval $name: waiting for an idle card"
    wait_idle; rc=$?
    if [ "$rc" -ne 0 ]; then return "$rc"; fi
    status "eval $name: the verifier scores $(rows_in "$examples") candidates, attempt $attempt"
    rm -f "$scores"
    watched "$RUN/scores/$name.log" kill $PY scripts/reranker/score.py --model $MODEL --init-adapter "$VERIFIER_INIT" \
        --verifier "$VERIFIER" --examples "$examples" --cases "$VAL" --out "$scores"
    rc=$?
    if [ "$rc" -eq "$PAUSED_RC" ]; then rm -f "$scores"; status "eval $name: paused; the scoring runs again on resume"; return "$PAUSED_RC"; fi
  done
  if [ "$(rows_in "$scores")" -ne "$(rows_in "$examples")" ]; then status "eval $name: scoring failed after $attempt attempts"; return 1; fi
  status "eval $name: done ($(rows_in "$samples") rows sampled, $(rows_in "$scores") candidates scored)"
}

arm() {   # <seed>: the gated round, then its chosen adapter's test v2 row and its samples
  local s=$1 out rc failed=0
  out=$(arm_of "$s")
  if ! fuel_ok; then status "s$s: no probe, or the start is under the fuel floor; the round does not run"; return 1; fi
  grpo_round "$out" "$s" --difficulty "$PROBE"; rc=$?
  if [ "$rc" -ne 0 ]; then return "$rc"; fi
  greedy_eval "$out" "$out/best" "$TEST" test "sft-gated-s$s"; rc=$?
  if [ "$rc" -eq "$PAUSED_RC" ]; then return "$rc"; fi
  if [ "$rc" -ne 0 ]; then failed=1; fi
  sample_eval "gated-s$s" "$out/best"; rc=$?
  if [ "$rc" -eq "$PAUSED_RC" ]; then return "$rc"; fi
  if [ "$rc" -ne 0 ]; then failed=1; fi
  return "$failed"
}

control() {   # <seed>: the ungated round from the same start, the same budget: the original sampler
  grpo_round "$(ctrl_of "$1")" "$1" --no-gate
}

report() {
  $PY scripts/grpo_sft_gated/report.py > "$RUN/report.log" 2>&1 \
    && status "report: $RUN/sft_gated.md" || { tail -3 "$RUN/report.log"; status "report FAILED"; }
}

stand_down() {   # <where>
  status "paused $1; to resume: bash scripts/grpo_sft_gated/launch.sh"
  exit 6
}

status "start: STEPS=\"$STEPS\" (pid $$)"
if paused; then status "PAUSE is set; bash scripts/grpo_sft_gated/launch.sh removes it and starts"; exit 6; fi
if has check; then
  check_stage; rc=$?
  if [ "$rc" -eq "$PAUSED_RC" ]; then stand_down "in the check"; fi
  if [ "$rc" -ne 0 ]; then status "stopping: the check did not pass"; exit 1; fi
fi
if has ref; then
  ref_stage; rc=$?
  if [ "$rc" -eq "$PAUSED_RC" ]; then stand_down "in the reference evals"; fi
  if [ "$rc" -ne 0 ]; then status "ref: incomplete; the rounds still run"; fi
  report
fi
if has probe; then
  probe_stage; rc=$?
  if [ "$rc" -eq "$PAUSED_RC" ]; then stand_down "in the probe"; fi
  if [ "$rc" -ne 0 ]; then status "probe: stopped (rc $rc); the gated rounds cannot run"; fi
  report
fi
for seed in 42 7; do
  if has "s$seed"; then
    arm "$seed"; rc=$?
    if [ "$rc" -eq "$PAUSED_RC" ]; then stand_down "at seed $seed"; fi
    if [ "$rc" -ne 0 ]; then status "s$seed: stopped (rc $rc)"; fi
    report
  fi
done
for seed in 42 7; do
  if has "u$seed"; then
    control "$seed"; rc=$?
    if [ "$rc" -eq "$PAUSED_RC" ]; then stand_down "in the control at seed $seed"; fi
    if [ "$rc" -ne 0 ]; then status "u$seed: stopped (rc $rc)"; fi
    report
  fi
done
status "done: $STEPS"
