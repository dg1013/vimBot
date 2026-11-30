#!/usr/bin/env bash
# GRPO with the wrong-answer penalty, the test that follows the discount run, by rules fixed before the run.
#
# Stages, in this order, each only if named in STEPS:
#   wait    no GPU: hold until the discount run's driver has exited after its last stage
#   choose  CPU: choose.py decides, once, which reward the penalty is tested on: the discount's if the discount
#           helped the samples, otherwise the plain reward
#   check   GPU: six gated steps with the penalty on 64 prompts from seed 42's start, in a throwaway folder,
#           paused after the first step with the STOP file and resumed, as a round would be;
#           CPU: gate.py, which passes only if the penalty is in the logged advantages and nothing else moved
#   s42     GPU: the penalty round from seed 42's start, then its final adapter's samples and scores
#   s7      the same from seed 7's start
# report.py (CPU) runs after every stage and works on partial results. The rounds it is compared with were
# sampled by the discount run; nothing is sampled twice.
#
# Every GPU stage waits for an idle card, and a stage whose log is quiet for STALL_MIN minutes is killed: a
# round is resumed from its newest complete checkpoint, sampling from the rows on disk, and the verifier's
# scoring is run again. A finished stage is skipped, so this script can be run any number of times. A failed
# check stops everything; a failed arm does not stop the other.
#
# To pause: bash scripts/grpo_penalty/pause.sh, which frees the card whichever run holds it. A round finishes
# its optimizer step, writes a checkpoint and exits (rc 3); nothing is lost. The driver then exits with 6.
# To resume: bash scripts/grpo_penalty/launch.sh, which resumes whatever is left of both runs.
#
# Never edit this file while it runs: bash reads it as it goes.
set -uo pipefail
cd "$(dirname "$0")/../.."
RUN=runs/grpo_penalty_2026-11-11
PREV=runs/grpo_discount_2026-11-11                        # the run this one follows; it sampled the comparison rounds
STEPS=${STEPS:-"wait choose check s42 s7"}
MODEL=qwen3.5-4b
RHO=0.5                                                   # the penalty's strength (penalty.py)
COLLAPSE_DROP=8                                           # a round stops itself at this many points below its
                                                          # step 0, two evaluations in a row
VAL=data/splits/val.jsonl
CONTROL_RUN=runs/grpo_opd_2026-11-04                      # the starts' probes, taken for the control rounds
VERIFIER=runs/reranker_2026-10-16/verifier-4b/best        # confirmed 2026-10-16, lambda 0
VERIFIER_INIT=runs/qwen3.5-4b-grpo-gated/best             # the policy that verifier was trained on top of
SAMPLE_SEED=20261111
SAMPLE_CALL=4                                             # prompts per sampling call: val's longest buffers
                                                          # do not fit at the probe's 16 (as on 2026-10-09)
PY=$HOME/miniconda3/envs/vimBot/bin/python                # direct, so the watchdog's kill reaches it
FREE_MIB=${FREE_MIB:-4500}
FREE_UTIL=${FREE_UTIL:-60}
MAX_WAIT=${MAX_WAIT:-28800}
STALL_MIN=${STALL_MIN:-30}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-3}
POLL=${POLL:-15}             # seconds between looks at PAUSE and at the stage's log
WAIT_POLL=${WAIT_POLL:-60}   # seconds between looks at the discount run while waiting for it
SLOW_STEP_S=${SLOW_STEP_S:-30}   # the control rounds ran at about 17 s per step
PAUSED_RC=3                  # the trainer's and probe_difficulty.py's own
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
pct() { $PY -c "import json; print(json.load(open('$1'))['metrics']['exec_match_pct'])" 2>/dev/null; }
rows_in() { if [ -f "$1" ]; then wc -l < "$1"; else echo 0; fi; }
# chosen <key>: base | alpha | label | reason, as choose.py recorded them
chosen() { $PY -c "import json; print(json.load(open('$RUN/chosen.json'))['$1'])"; }
arm_of() { echo "runs/qwen3.5-4b-opd27b-grpo-$(chosen label)-s$1"; }
start_of() { $PY -c "import json; print(json.load(open('runs/qwen3.5-4b-opd27b-s$1/chosen.json'))['adapter'])"; }
prev_running() { local pid; pid=$(cat "$PREV/driver.pid" 2>/dev/null); [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; }
prev_done() { ! prev_running && tail -1 "$PREV/status.txt" 2>/dev/null | grep -q " done: "; }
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
          status "WARNING: slower than ${SLOW_STEP_S} s per step (the control rounds ran at about 17); the card may be shared or paging"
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

wait_prev() {   # hold until the discount run's driver has exited after its last stage; a pause request ends the wait
  local waited=0
  if prev_done; then status "wait: the discount run has finished"; return 0; fi
  status "wait: for the discount run in $PREV to finish; nothing here uses the card until then"
  touch "$RUN/WAITING"
  while ! prev_done; do
    if paused; then rm -f "$RUN/WAITING"; return "$PAUSED_RC"; fi
    sleep "$WAIT_POLL"
    waited=$((waited + WAIT_POLL))
    if [ $((waited % 3600)) -eq 0 ]; then
      status "wait: $((waited / 3600)) h so far; the discount run says: $(tail -1 "$PREV/status.txt" 2>/dev/null | cut -c27-150)"
    fi
  done
  rm -f "$RUN/WAITING"
  status "wait: the discount run has finished"
}

choose_stage() {   # which reward the penalty is tested on: decided once, by the pre-registered rule
  if [ ! -f "$RUN/chosen.json" ]; then
    $PY scripts/grpo_penalty/choose.py --out "$RUN/chosen.json" > "$RUN/choose.log" 2>&1 \
      || { status "choose FAILED; see $RUN/choose.log"; return 1; }
  fi
  status "choose: base $(chosen base), discount alpha $(chosen alpha): $(chosen reason)"
}

check_stage() {   # the round's whole path, small, with the penalty on, paused once and resumed; then the gate
  local out=$RUN/check adapter rc helper alpha
  if [ -f "$RUN/gate.json" ] && grep -q '"pass": true' "$RUN/gate.json"; then status "check: passed already"; return 0; fi
  adapter=$(start_of 42) || return 1
  alpha=$(chosen alpha) || return 1
  mkdir -p "$out"
  # --cliff-frac 0.3 and --logging-steps 1 are the check's own: they make sure groups with no right answer are
  # drawn and logged, so the gate has a penalized group to read. The rounds use the trainer's defaults.
  local cmd=($PY scripts/grpo_penalty/train_grpo_penalty.py --model $MODEL --adapter "$adapter"
             --run-name grpo-penalty-check --out-dir "$out" --val "$out/val24.jsonl" --limit 64 --max-steps 6
             --eval-every 3 --eval-subset 8 --print-completions 0 --match-discount "$alpha" --wrong-penalty "$RHO"
             --cliff-frac 0.3 --logging-steps 1 --difficulty "$CONTROL_RUN/difficulty_probe_s42.jsonl")
  if [ ! -f "$out/grpo_val.json" ] && ! has_checkpoint "$out"; then
    head -24 "$VAL" > "$out/val24.jsonl"
    status "check: waiting for an idle card"
    wait_idle; rc=$?
    if [ "$rc" -ne 0 ]; then return "$rc"; fi
    status "check: six steps with the penalty from $adapter, to be paused after the first the way a round is paused"
    ( n=0; while [ "$n" -lt 450 ] && ! grep -qa ' 1/6 \[' "$out/train.log" 2>/dev/null; do sleep 2; n=$((n + 1)); done
      touch "$out/STOP" ) 9>&- &
    helper=$!
    watched "$out/train.log" "$out/STOP" "${cmd[@]}"; rc=$?
    kill "$helper" 2>/dev/null
    if paused; then return "$PAUSED_RC"; fi
    if [ "$rc" -eq "$PAUSED_RC" ] && has_checkpoint "$out"; then
      cp "$out/PAUSED" "$RUN/check_paused.json" 2>/dev/null
      status "check: paused with a checkpoint: $(cat "$out/PAUSED" 2>/dev/null | tr -d '\n')"
    elif [ ! -f "$out/grpo_val.json" ]; then
      status "check FAILED (rc $rc) before any checkpoint; see $out/train.log"; return 1
    fi
  fi
  if [ ! -f "$out/grpo_val.json" ]; then
    status "check: waiting for an idle card"
    wait_idle; rc=$?
    if [ "$rc" -ne 0 ]; then return "$rc"; fi
    status "check: resuming from the checkpoint"
    watched "$out/train.log" "$out/STOP" "${cmd[@]}" --resume; rc=$?
    if [ ! -f "$out/grpo_val.json" ]; then
      if [ "$rc" -eq "$PAUSED_RC" ]; then return "$PAUSED_RC"; fi
      status "check FAILED on the resume (rc $rc); see $out/train.log"; return 1
    fi
  fi
  if ls "$out"/train_config.resume-*.json > /dev/null 2>&1; then
    status "check: the pause and the resume both worked ($(ls "$out" | grep -c '^train_config.resume-') resume)"
  else
    status "check: finished in one attempt, so the pause path was not exercised here"
  fi
  $PY scripts/grpo_penalty/gate.py "$out" --strength "$RHO" --alpha "$alpha" --out "$RUN/gate.json" > "$RUN/gate.log" 2>&1
  rc=$?
  if [ "$rc" -eq 0 ]; then status "check: passed; the gate found the penalty in the logged advantages and nothing else moved"; return 0; fi
  status "check: the gate FAILED (rc $rc); see $RUN/gate.log"; return 1
}

grpo_round() {   # <seed> <adapter> <probe file>: resumed, never restarted
  local s=$1 adapter=$2 probe=$3 out attempt=0 rc alpha
  out=$(arm_of "$s")
  alpha=$(chosen alpha) || return 1
  if [ -f "$out/grpo_val.json" ]; then status "round s$s: done already ($out/grpo_val.json)"; return 0; fi
  if [ ! -f "$adapter/adapter_config.json" ]; then status "round s$s: no adapter at $adapter"; return 1; fi
  if [ ! -s "$probe" ]; then status "round s$s: no probe at $probe"; return 1; fi
  mkdir -p "$out"
  while [ $attempt -lt $MAX_ATTEMPTS ]; do
    attempt=$((attempt + 1))
    local resume=()
    if has_checkpoint "$out"; then resume=(--resume); fi
    status "round s$s: waiting for an idle card"
    wait_idle; rc=$?
    if [ "$rc" -ne 0 ]; then return "$rc"; fi
    status "round s$s attempt $attempt ${resume[*]:-(fresh)}: from $adapter -> $out"
    watched "$out/train.log" "$out/STOP" $PY scripts/grpo_penalty/train_grpo_penalty.py --model $MODEL --adapter "$adapter" \
        --run-name "$(basename "$out")" --out-dir "$out" --wandb --print-completions 0 --seed "$s" \
        --difficulty "$probe" --match-discount "$alpha" --wrong-penalty "$RHO" --collapse-drop "$COLLAPSE_DROP" "${resume[@]}"
    rc=$?
    if [ -f "$out/grpo_val.json" ]; then
      status "round s$s: done; full val $(pct "$out/grpo_val.json")%"
      if [ -f "$out/STOPPED_EARLY" ]; then status "round s$s: it stopped itself early: $(cat "$out/STOPPED_EARLY" | cut -c1-200)"; fi
      return 0
    fi
    if [ "$rc" -eq "$PAUSED_RC" ]; then
      status "round s$s: paused with a checkpoint: $(cat "$out/PAUSED" 2>/dev/null | tr -d '\n')"; return "$PAUSED_RC"
    fi
    if grep -q "exceeds --max-hours" "$out/train.log" 2>/dev/null; then
      status "round s$s: stopped by its own 12 h projection; not resuming"; return 1
    fi
    status "round s$s attempt $attempt failed (rc $rc)"
  done
  return 1
}

arm() {   # <seed>: the penalty round, then its final adapter's samples and scores
  local s=$1 adapter rc
  adapter=$(start_of "$s") || { status "s$s: no chosen adapter"; return 1; }
  grpo_round "$s" "$adapter" "$CONTROL_RUN/difficulty_probe_s$s.jsonl"; rc=$?
  if [ "$rc" -ne 0 ]; then return "$rc"; fi
  sample_eval "$(chosen label)-s$s" "$(arm_of "$s")/final"
}

report() {
  $PY scripts/grpo_penalty/report.py > "$RUN/report.log" 2>&1 \
    && status "report: $RUN/penalty.md" || { tail -3 "$RUN/report.log"; status "report FAILED"; }
}

stand_down() {   # <where>
  status "paused $1; to resume: bash scripts/grpo_penalty/launch.sh"
  exit 6
}

status "start: STEPS=\"$STEPS\" (pid $$)"
if paused; then status "PAUSE is set; bash scripts/grpo_penalty/launch.sh removes it and starts"; exit 6; fi
if has wait; then
  wait_prev; rc=$?
  if [ "$rc" -eq "$PAUSED_RC" ]; then stand_down "while waiting for the discount run"; fi
fi
if has choose; then
  choose_stage || { status "stopping: no base was chosen"; exit 1; }
fi
if [ ! -f "$RUN/chosen.json" ]; then status "stopping: $RUN/chosen.json is missing; the choose stage writes it"; exit 1; fi
if has check; then
  check_stage; rc=$?
  if [ "$rc" -eq "$PAUSED_RC" ]; then stand_down "in the check"; fi
  if [ "$rc" -ne 0 ]; then status "stopping: the check did not pass"; exit 1; fi
fi
for seed in 42 7; do
  if has "s$seed"; then
    arm "$seed"; rc=$?
    if [ "$rc" -eq "$PAUSED_RC" ]; then stand_down "at seed $seed"; fi
    if [ "$rc" -ne 0 ]; then status "s$seed: stopped (rc $rc)"; fi
    report
  fi
done
status "done: $STEPS"
