#!/usr/bin/env bash
# PAUSE whichever of the two chained runs holds the card, and wait until it has stopped.
#   the discount run is going   its own pause.sh stops it. The penalty run stays armed: its driver only waits,
#                               uses no GPU, and starts nothing until the discount run has finished.
#   the penalty run is going    a round finishes its optimizer step (about 17 s; up to about 4 minutes if an
#                               evaluation is in flight), writes a checkpoint and exits; nothing is lost.
#                               Sampling keeps its rows; the verifier's scoring is run again on resume.
# The card is free when this returns. Resume with: bash scripts/grpo_penalty/launch.sh
#
#   bash scripts/grpo_penalty/pause.sh
cd "$(dirname "$0")/../.." || exit 1
RUN=runs/grpo_penalty_2026-11-11
PREV=runs/grpo_discount_2026-11-11
mkdir -p "$RUN"
prev_running() { local pid; pid=$(cat "$PREV/driver.pid" 2>/dev/null); [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; }
prev_finished() { tail -1 "$PREV/status.txt" 2>/dev/null | grep -q " done: "; }
running() { ! flock -n "$RUN/driver.lock" true 2>/dev/null; }
if prev_running; then
  echo "the discount run holds the card; pausing it. The penalty run stays armed and uses no GPU while it waits."
  bash scripts/grpo_discount/pause.sh
  echo "resume both with: bash scripts/grpo_penalty/launch.sh"
  exit 0
fi
if running && [ -f "$RUN/WAITING" ] && ! prev_finished; then
  echo "nothing is using the card: the discount run is stopped, and the penalty run is waiting for it."
  echo "resume both with: bash scripts/grpo_penalty/launch.sh"
  exit 0
fi
touch "$RUN/PAUSE"
if ! running; then
  echo "nothing is running. PAUSE is set; bash scripts/grpo_penalty/launch.sh removes it and starts."
  exit 0
fi
echo "pause requested (driver pid $(cat "$RUN/driver.pid" 2>/dev/null)); waiting for the stage in flight to stop"
waited=0
while running; do
  sleep 5
  waited=$((waited + 5))
  if [ $((waited % 60)) -eq 0 ]; then echo "  still stopping after ${waited} s: $(tail -1 "$RUN/status.txt" 2>/dev/null)"; fi
done
echo "stopped after ${waited} s. The card is free."
tail -4 "$RUN/status.txt" 2>/dev/null
echo "resume: bash scripts/grpo_penalty/launch.sh"
