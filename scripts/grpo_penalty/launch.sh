#!/usr/bin/env bash
# Start or RESUME everything that is left of the two chained runs, detached:
#   1. the discount run, if it is neither finished nor running (its own launch.sh);
#   2. this run's driver, which waits for the discount run to finish and then runs the penalty test.
# Safe to run at any time: finished stages are skipped, a paused or interrupted round continues from its
# newest complete checkpoint, and a driver that is already going is left alone.
#
#   bash scripts/grpo_penalty/launch.sh
#
# Progress: tail -f runs/grpo_penalty_2026-11-11/status.txt   (and runs/grpo_discount_2026-11-11/status.txt)
# Pause:    bash scripts/grpo_penalty/pause.sh
cd "$(dirname "$0")/../.." || exit 1
RUN=runs/grpo_penalty_2026-11-11
PREV=runs/grpo_discount_2026-11-11
mkdir -p "$RUN"
prev_running() { local pid; pid=$(cat "$PREV/driver.pid" 2>/dev/null); [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; }
prev_finished() { tail -1 "$PREV/status.txt" 2>/dev/null | grep -q " done: "; }
if prev_running; then
  echo "the discount run: going (driver pid $(cat "$PREV/driver.pid"))"
elif prev_finished; then
  echo "the discount run: finished"
else
  echo "the discount run: stopped before its end; resuming it"
  bash scripts/grpo_discount/launch.sh | sed 's/^/    /'
fi
exec 8> "$RUN/driver.lock"
if ! flock -n 8; then
  echo "the penalty run: going (driver pid $(cat "$RUN/driver.pid" 2>/dev/null)); nothing to do"
  echo "progress: tail -f $RUN/status.txt"
  exit 0
fi
flock -u 8
exec 8>&-
if [ -f "$RUN/PAUSE" ]; then rm -f "$RUN/PAUSE"; echo "pause request removed"; fi
STEPS=${STEPS:-} setsid nohup bash -c 'if [ -z "$STEPS" ]; then unset STEPS; fi; exec bash scripts/grpo_penalty/run.sh' \
    > /dev/null 2>&1 < /dev/null &
sleep 3
echo "the penalty run: launched (driver pid $(cat "$RUN/driver.pid" 2>/dev/null))"
echo "progress: tail -f $RUN/status.txt"
echo "pause:    bash scripts/grpo_penalty/pause.sh"
tail -2 "$RUN/status.txt" 2>/dev/null
