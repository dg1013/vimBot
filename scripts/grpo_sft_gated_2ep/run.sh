#!/usr/bin/env bash
# Two difficulty-gated epochs straight from the SFT adapter, against the served chain at its own budget
#
# The served 4B is SFT -> GRPO run 1 (ungated, one epoch) -> one gated round: 1,636 steps after one probe. The
# 2026-11-23 run gave the gate one epoch from the SFT adapter, half that budget. Each arm here CONTINUES one of
# those rounds from its checkpoint-818 to step 1,636, with the same recipe, gate, probe and seed: one gated run of
# two epochs from the SFT adapter. The arm's folder starts as a copy of the round's resume state, checked byte for
# byte; the round itself is only read.
#
# Stages, in this order, each only if named in STEPS:
#   check  GPU: the continuation path, small: a copy of seed 42's resume state in a throwaway folder resumed for
#               two steps (819-820) on a 24-row val, with the evaluation and the final val; then the wiring checks
#   stack  GPU: the served adapter's greedy full val, re-measured, against its recorded rows
#   x42    CPU: copy the seed-42 round's resume state; GPU: resume it with --epochs 2 to step 1,636; then the
#               chosen adapter's test v2 row and its 8 samples per val row with the verifier's scores
#   x7     the same at seed 7
# report.py (CPU) runs after every stage and works on partial results.
#
# Every GPU stage waits for an idle card, and a stage whose log is quiet for STALL_MIN minutes is
# killed: a continuation is resumed from its newest complete checkpoint, sampling from the rows on
# disk, and a greedy eval or the verifier's scoring is run again. A finished stage is skipped, so this
# script can be run any number of times. A failed check stops everything; a failed stack check or arm
# does not stop what follows.
#
# To pause: bash scripts/grpo_sft_gated_2ep/pause.sh (or touch $RUN/PAUSE, or send this driver SIGTERM).
#   a continuation finishes its optimizer step, writes a checkpoint and exits (rc 3); nothing is lost
#   sampling       finishes the call in flight and keeps its rows
#   a greedy eval  is stopped and run again on resume (about 10 minutes of work)
#   and scoring
# The driver then exits with 6. To resume: bash scripts/grpo_sft_gated_2ep/launch.sh, which removes
# $RUN/PAUSE and starts this script again. PAUSE stays until then, so nothing restarts by accident.
#
# Never edit this file while it runs: bash reads it as it goes.
set -uo pipefail
cd "$(dirname "$0")/../.."
CKPT="$PWD/scripts/checkpoints.py"   # the trainers' own test of which checkpoint a run can continue from
RUN=runs/grpo_sft_gated_2ep_2026-11-24
STEPS=${STEPS:-"check stack x42 x7"}
MODEL=qwen3.5-4b
START=runs/qwen3.5-4b-sft/best                  # SFT round 1: where the 2026-11-23 rounds started
SERVED=runs/qwen3.5-4b-grpo-gated/best          # the served 4B: SFT -> GRPO run 1 -> one gated round
PROBE=runs/grpo_sft_gated_2026-11-23/difficulty_probe_sft.jsonl   # the probe those rounds were fed, fed again
RESUME_STEP=818                                 # one epoch: 6,548 train prompts // 8 per step
EPOCHS=2                                        # the served chain's budget: 1,636 steps
STATE_FILES="eval_history.jsonl difficulty_log.jsonl gate_history.json train_config.json"
VAL=data/splits/val.jsonl
TEST=data/splits/test.jsonl                     # test v2, 429 rows
VERIFIER=runs/reranker_2026-10-16/verifier-4b/best        # confirmed 2026-10-16, lambda 0
VERIFIER_INIT=runs/qwen3.5-4b-grpo-gated/best             # the policy that verifier was trained on top of
SAMPLE_SEED=20261123                            # the one-epoch arms' own: an adapter the second epoch left
                                                # unchanged draws as its first epoch did
SAMPLE_CALL=4                                   # prompts per sampling call: val's longest buffers do not
                                                # fit at the probe's 16 (2026-10-09, 2026-11-11)
PY=$HOME/miniconda3/envs/vimBot/bin/python      # direct, so the watchdog's kill reaches it
FREE_MIB=${FREE_MIB:-4500}
FREE_UTIL=${FREE_UTIL:-60}
MAX_WAIT=${MAX_WAIT:-28800}
STALL_MIN=${STALL_MIN:-30}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-3}
POLL=${POLL:-15}                 # seconds between looks at PAUSE and at the stage's log
SLOW_STEP_S=${SLOW_STEP_S:-30}   # the 2026-11-23 rounds ran at about 15.7 s per step
PAUSED_RC=3                      # the trainer's and probe_difficulty.py's own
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
sha() { sha256sum "$1" | cut -d' ' -f1; }
src_of() { echo "runs/qwen3.5-4b-sft-gated-s$1"; }
arm_of() { echo "runs/qwen3.5-4b-sft-gated-2ep-s$1"; }
trap 'touch "$RUN/PAUSE"; status "signal received: taken as a pause request"' TERM INT

has_checkpoint() {   # <folder>: holds a checkpoint the trainer will resume from; the trainer's own test, from the same code
  python3 "$CKPT" latest "$1" > /dev/null 2>&1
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
          status "WARNING: slower than ${SLOW_STEP_S} s per step (the 2026-11-23 rounds ran at about 15.7); the card may be shared or paging"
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

seed_state() {   # <seed> <dst>: a finished round's resume state, copied and checked byte for byte; never into an existing folder
  local s=$1 dst=$2 src tmp f
  src=$(src_of "$s")
  if [ -d "$dst" ]; then return 0; fi
  if ! python3 "$CKPT" problem "$src/checkpoint-$RESUME_STEP" > /dev/null 2>&1 || [ ! -f "$src/grpo_val.json" ]; then
    status "x$s: $src has no finished round with a complete checkpoint-$RESUME_STEP"; return 1
  fi
  tmp=$dst.copying
  rm -rf "$tmp"
  mkdir -p "$tmp"
  if ! cp -a "$src/checkpoint-$RESUME_STEP" "$src/best" "$tmp/"; then rm -rf "$tmp"; status "x$s: copying from $src failed"; return 1; fi
  for f in $STATE_FILES; do
    if ! cp -a "$src/$f" "$tmp/"; then rm -rf "$tmp"; status "x$s: copying $f from $src failed"; return 1; fi
  done
  if [ "$(sha "$tmp/checkpoint-$RESUME_STEP/adapter_model.safetensors")" != "$(sha "$src/final/adapter_model.safetensors")" ] \
      || [ "$(sha "$tmp/best/adapter_model.safetensors")" != "$(sha "$src/best/adapter_model.safetensors")" ]; then
    rm -rf "$tmp"; status "x$s: the copy does not match $src byte for byte"; return 1
  fi
  printf '{"source": "%s", "step": %d, "checkpoint_sha256": "%s", "best_sha256": "%s", "copied": "%s"}\n' \
      "$src" "$RESUME_STEP" "$(sha "$tmp/checkpoint-$RESUME_STEP/adapter_model.safetensors")" \
      "$(sha "$tmp/best/adapter_model.safetensors")" "$(date -Is)" > "$tmp/seeded_from.json"
  mv "$tmp" "$dst"
  status "x$s: $dst seeded from $src at step $RESUME_STEP (both adapters match byte for byte)"
}

check_stage() {   # the continuation path, small: copy, resume, two steps, the evaluation, the final val, the wiring
  local out=$RUN/check rc
  if [ -f "$out/check.ok" ]; then status "check: passed already"; return 0; fi
  if [ ! -f "$START/adapter_config.json" ]; then status "check: no adapter at $START"; return 1; fi
  rm -rf "$out"                 # a throwaway folder: an unfinished check starts again from nothing
  seed_state 42 "$out" || { status "check FAILED: the resume state could not be copied"; return 1; }
  head -24 "$VAL" > "$out/val24.jsonl"
  status "check: waiting for an idle card"
  wait_idle; rc=$?
  if [ "$rc" -ne 0 ]; then return "$rc"; fi
  status "check: steps $((RESUME_STEP + 1))-$((RESUME_STEP + 2)) from a copy of $(src_of 42)'s checkpoint-$RESUME_STEP"
  watched "$out/train.log" "$out/STOP" $PY scripts/train_grpo_gated.py --model $MODEL --adapter "$START" \
      --run-name grpo-sft-gated-2ep-check --out-dir "$out" --val "$out/val24.jsonl" --seed 42 --difficulty "$PROBE" \
      --epochs "$EPOCHS" --max-steps $((RESUME_STEP + 2)) --eval-every 2 --eval-subset 8 --print-completions 0 --resume
  rc=$?
  if [ "$rc" -eq "$PAUSED_RC" ]; then return "$PAUSED_RC"; fi
  if $PY scripts/grpo_sft_gated_2ep/report.py --check "$out" --source "$(src_of 42)" \
      --end-step $((RESUME_STEP + 2)) >> "$out/train.log" 2>&1; then
    touch "$out/check.ok"; status "check: passed"; return 0
  fi
  status "check FAILED (trainer rc $rc); the wiring checks are at the end of $out/train.log"; return 1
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

stack_stage() {   # the served adapter on today's stack; report.py reads it against the recorded rows
  greedy_eval "$RUN/stack/served" "$SERVED" "$VAL" val "stack-served"
}

continue_round() {   # <seed>: the copied round, resumed for its second epoch; resumed, never restarted
  local s=$1 out attempt=0 rc
  out=$(arm_of "$s")
  if [ -f "$out/grpo_val.json" ]; then status "x$s: the continuation is done already"; return 0; fi
  if [ ! -f "$START/adapter_config.json" ]; then status "x$s: no adapter at $START"; return 1; fi
  seed_state "$s" "$out" || return 1
  while [ $attempt -lt $MAX_ATTEMPTS ]; do
    attempt=$((attempt + 1))
    if ! has_checkpoint "$out"; then status "x$s: no complete checkpoint in $out"; return 1; fi
    status "x$s: waiting for an idle card"
    wait_idle; rc=$?
    if [ "$rc" -ne 0 ]; then return "$rc"; fi
    status "x$s attempt $attempt: --resume to step $((RESUME_STEP * EPOCHS)) at seed $s, fed $PROBE"
    watched "$out/train.log" "$out/STOP" $PY scripts/train_grpo_gated.py --model $MODEL --adapter "$START" \
        --run-name "$(basename "$out")" --out-dir "$out" --wandb --print-completions 0 --seed "$s" \
        --difficulty "$PROBE" --epochs "$EPOCHS" --resume
    rc=$?
    if [ -f "$out/grpo_val.json" ]; then status "x$s: done; full val $(pct "$out/grpo_val.json")%"; return 0; fi
    if [ "$rc" -eq "$PAUSED_RC" ]; then
      status "x$s: paused with a checkpoint: $(cat "$out/PAUSED" 2>/dev/null | tr -d '\n')"; return "$PAUSED_RC"
    fi
    if grep -q "exceeds --max-hours" "$out/train.log" 2>/dev/null; then
      status "x$s: stopped by its own 12 h projection; not resuming"; return 1
    fi
    status "x$s attempt $attempt failed (rc $rc)"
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

arm() {   # <seed>: the continuation, then its chosen adapter's test v2 row and its samples
  local s=$1 out rc failed=0
  out=$(arm_of "$s")
  continue_round "$s"; rc=$?
  if [ "$rc" -ne 0 ]; then return "$rc"; fi
  greedy_eval "$out" "$out/best" "$TEST" test "sft-gated-2ep-s$s"; rc=$?
  if [ "$rc" -eq "$PAUSED_RC" ]; then return "$rc"; fi
  if [ "$rc" -ne 0 ]; then failed=1; fi
  sample_eval "gated-2ep-s$s" "$out/best"; rc=$?
  if [ "$rc" -eq "$PAUSED_RC" ]; then return "$rc"; fi
  if [ "$rc" -ne 0 ]; then failed=1; fi
  return "$failed"
}

report() {
  $PY scripts/grpo_sft_gated_2ep/report.py > "$RUN/report.log" 2>&1 \
    && status "report: $RUN/sft_gated_2ep.md" || { tail -3 "$RUN/report.log"; status "report FAILED"; }
}

stand_down() {   # <where>
  status "paused $1; to resume: bash scripts/grpo_sft_gated_2ep/launch.sh"
  exit 6
}

status "start: STEPS=\"$STEPS\" (pid $$)"
if paused; then status "PAUSE is set; bash scripts/grpo_sft_gated_2ep/launch.sh removes it and starts"; exit 6; fi
if has check; then
  check_stage; rc=$?
  if [ "$rc" -eq "$PAUSED_RC" ]; then stand_down "in the check"; fi
  if [ "$rc" -ne 0 ]; then status "stopping: the check did not pass"; exit 1; fi
fi
if has stack; then
  stack_stage; rc=$?
  if [ "$rc" -eq "$PAUSED_RC" ]; then stand_down "in the stack check"; fi
  if [ "$rc" -ne 0 ]; then status "stack: incomplete; the continuations still run"; fi
  report
fi
for seed in 42 7; do
  if has "x$seed"; then
    arm "$seed"; rc=$?
    if [ "$rc" -eq "$PAUSED_RC" ]; then stand_down "at seed $seed"; fi
    if [ "$rc" -ne 0 ]; then status "x$seed: stopped (rc $rc)"; fi
    report
  fi
done
status "done: $STEPS"
