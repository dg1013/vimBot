#!/usr/bin/env bash
# Start or RESUME the two-gated-epoch run, detached. Safe to run at any time: finished stages are skipped, a
# paused or interrupted continuation resumes from its newest complete checkpoint, sampling continues from the
# rows on disk. If the run is already going this does nothing.
#
#   bash scripts/grpo_sft_gated_2ep/launch.sh                       # the stages that are left
#   STEPS="x7" bash scripts/grpo_sft_gated_2ep/launch.sh            # one stage only
#
# Progress: tail -f runs/grpo_sft_gated_2ep_2026-11-24/status.txt
# Pause:    bash scripts/grpo_sft_gated_2ep/pause.sh
cd "$(dirname "$0")/../.." || exit 1
RUN=runs/grpo_sft_gated_2ep_2026-11-24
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
STEPS=${STEPS:-} setsid nohup bash -c 'if [ -z "$STEPS" ]; then unset STEPS; fi; exec bash scripts/grpo_sft_gated_2ep/run.sh' \
    > /dev/null 2>&1 < /dev/null &
# The 12 h stop for the continuations: the trainer's own guard never fires on a resumed run (pace_guard.py). It
# waits for the driver, writes a continuation's STOP file if its projection passes PACE_MAX_HOURS, and exits with
# the driver. After such a stop, resume only with sign-off, with PACE_MAX_HOURS set to what was agreed.
setsid nohup "$HOME/miniconda3/envs/vimBot/bin/python" scripts/grpo_sft_gated_2ep/pace_guard.py \
    --max-hours "${PACE_MAX_HOURS:-12}" >> "$RUN/pace_guard.log" 2>&1 < /dev/null &
sleep 3
echo "launched (driver pid $(cat "$RUN/driver.pid" 2>/dev/null))"
echo "progress: tail -f $RUN/status.txt"
echo "pause:    bash scripts/grpo_sft_gated_2ep/pause.sh"
tail -3 "$RUN/status.txt" 2>/dev/null
