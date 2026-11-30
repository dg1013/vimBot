#!/usr/bin/env bash
# Start or RESUME the discount run, detached. Safe to run at any time: finished stages are skipped, a
# paused or interrupted round continues from its newest complete checkpoint, sampling continues from
# the rows on disk. If the run is already going this does nothing.
#
#   bash scripts/grpo_discount/launch.sh                 # everything that is left
#   STEPS="check ref" bash scripts/grpo_discount/launch.sh   # only the named stages
#
# Progress: tail -f runs/grpo_discount_2026-11-11/status.txt
# Pause:    bash scripts/grpo_discount/pause.sh
cd "$(dirname "$0")/../.." || exit 1
RUN=runs/grpo_discount_2026-11-11
mkdir -p "$RUN"
exec 8> "$RUN/driver.lock"
if ! flock -n 8; then
  echo "already running (driver pid $(cat "$RUN/driver.pid" 2>/dev/null)); nothing to do"
  echo "progress: tail -f $RUN/status.txt"
  exit 0
fi
flock -u 8
exec 8>&-
if [ -f "$RUN/PAUSE" ]; then rm -f "$RUN/PAUSE"; echo "pause request removed"; fi
STEPS=${STEPS:-} setsid nohup bash -c 'if [ -z "$STEPS" ]; then unset STEPS; fi; exec bash scripts/grpo_discount/run.sh' \
    > /dev/null 2>&1 < /dev/null &
sleep 3
echo "launched (driver pid $(cat "$RUN/driver.pid" 2>/dev/null))"
echo "progress: tail -f $RUN/status.txt"
echo "pause:    bash scripts/grpo_discount/pause.sh"
tail -3 "$RUN/status.txt" 2>/dev/null
