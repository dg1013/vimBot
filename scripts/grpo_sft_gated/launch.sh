#!/usr/bin/env bash
# Start or RESUME the gated-from-SFT run, detached. Safe to run at any time: finished stages are
# skipped, a paused or interrupted round continues from its newest complete checkpoint, the probe and
# sampling continue from the rows on disk. If the run is already going this does nothing.
#
#   bash scripts/grpo_sft_gated/launch.sh                          # the default stages that are left
#   STEPS="check ref probe s42 s7 u42 u7" bash scripts/grpo_sft_gated/launch.sh   # with the ungated controls
#
# Progress: tail -f runs/grpo_sft_gated_2026-11-23/status.txt
# Pause:    bash scripts/grpo_sft_gated/pause.sh
cd "$(dirname "$0")/../.." || exit 1
RUN=runs/grpo_sft_gated_2026-11-23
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
STEPS=${STEPS:-} setsid nohup bash -c 'if [ -z "$STEPS" ]; then unset STEPS; fi; exec bash scripts/grpo_sft_gated/run.sh' \
    > /dev/null 2>&1 < /dev/null &
sleep 3
echo "launched (driver pid $(cat "$RUN/driver.pid" 2>/dev/null))"
echo "progress: tail -f $RUN/status.txt"
echo "pause:    bash scripts/grpo_sft_gated/pause.sh"
tail -3 "$RUN/status.txt" 2>/dev/null
