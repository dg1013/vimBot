#!/usr/bin/env bash
# PAUSE the discount run wherever it is, and wait until it has stopped.
#   a round     finishes its optimizer step (about 17 s; up to about 4 minutes if an evaluation is in
#               flight), writes a checkpoint and exits; nothing is lost
#   sampling    finishes the call in flight and keeps its rows
#   scoring     is stopped and run again on resume (a few minutes of work)
# The card is free when this returns. Resume with: bash scripts/grpo_discount/launch.sh
#
#   bash scripts/grpo_discount/pause.sh
cd "$(dirname "$0")/../.." || exit 1
RUN=runs/grpo_discount_2026-11-11
mkdir -p "$RUN"
touch "$RUN/PAUSE"
running() { ! flock -n "$RUN/driver.lock" true 2>/dev/null; }
if ! running; then
  echo "nothing is running. PAUSE is set; bash scripts/grpo_discount/launch.sh removes it and starts."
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
echo "resume: bash scripts/grpo_discount/launch.sh"
