#!/usr/bin/env bash
# KnowNo on vimBot: the whole run in one detached driver, by rules fixed before the run.
#
#   prep            CPU      each row's options and their truth, from the served 4B's samples on disk
#   pick_full       9B, NF4  the simulated picker on every row's full menu
#   mcqa_served     4B       KnowNo's own score: the served 4B's probability for each lettered option
#   mcqa_base       4B       the same from the base 4B, no adapter
#   menus_v         CPU      the menus the verifier-scored system shows at each level, not yet picked from
#   pick_v          9B, NF4  the picker on those
#   menus_m_served  CPU      the same for the system scored by the served 4B's letters
#   pick_m_served   9B, NF4
#   menus_m_base    CPU      and by the base 4B's letters
#   pick_m_base     9B, NF4
#   report          CPU      report.md, report.json; also rebuilt after every stage above, so one always exists
#
# Its waiting and retrying are scripts/serve27b/run.sh's, sourced below: nothing starts on a busy card, a stage
# that dies is retried, a pace that falls threefold yields the card, a stage already done is skipped (so a
# relaunch resumes), and a second launch waits its turn for the card. A picker tier that would end after DEADLINE
# is not started; the report then says which menus were never put to the picker. A failed stage does not hold the
# stages after it: the report is built from whatever exists.
#
#   setsid nohup bash scripts/knowno/run.sh > /dev/null 2>&1 < /dev/null &      # progress: $RUN/status.txt
#   touch runs/knowno_2026-11-13/PAUSE      # stops after the batch in flight and frees the card
#   rm -f runs/knowno_2026-11-13/PAUSE; setsid nohup bash scripts/knowno/run.sh > /dev/null 2>&1 < /dev/null &   # resumes
#
# Never edit this file while it runs: bash reads it as it goes.
set -uo pipefail
RUN=${RUN:-runs/knowno_2026-11-13}
STEPS=${STEPS:-"prep pick_full mcqa_served mcqa_base menus_v pick_v menus_m_served pick_m_served menus_m_base pick_m_base report"}
RETRIES=${RETRIES:-2}
# Idle: the picker peaks near 15 GB of its own and the card pages past about 23,500 MiB, so at most 7,000 MiB may
# be in use before a stage starts. The desktop held 4,600 when the run was made.
FREE_MIB=${FREE_MIB:-7000}
DEADLINE=${DEADLINE:-}           # hh:mm: no picker tier starts that would end after it; empty, no limit
KSELF=$(readlink -f "${BASH_SOURCE[0]}")
source "$(dirname "$KSELF")/../serve27b/run.sh"
K=scripts/knowno

# Every GPU stage here is its own process, so its phase counts as not up: the driver waits for an idle card first,
# and there is no endpoint to start or stop.
is_up() { case "$1" in gpu) return 1 ;; *) return 0 ;; esac; }
start_ep() { return 0; }
stop_ep() { return 0; }
cleanup() { :; }

pick_step() {   # tier. The picker's 6 (not started: past the deadline) is a finished stage with nothing in it
  local rc
  $PY $K/picker.py --run "$RUN" --tier "$1" --deadline "$DEADLINE" --stop-file "$RUN/PAUSE" --limit "$LIMIT"
  rc=$?
  if [ "$rc" -eq 6 ]; then touch "$RUN/skipped_pick_$1"; return 0; fi
  return "$rc"
}

report_now() {
  if $PY $K/report.py --run "$RUN" > "$RUN/report.log" 2>&1; then
    status "report: rebuilt ($(tail -1 "$RUN/report.log" | cut -c1-120))"
  else
    status "report: failed ($(tail -1 "$RUN/report.log" | cut -c1-120))"
  fi
}

soft() {   # a stage whose failure the chain survives: 2 (paused) stops the chain, anything else goes on
  local name=$1 r
  step "$@"; r=$?
  if [ "$r" -eq 2 ]; then return 2; fi
  if [ "$r" -ne 0 ]; then status "$name: failed (rc $r); what depends on it will be missing from the report; going on"; fi
  return 0
}

chain() {
  local r s t
  status "start: steps $STEPS; limit $LIMIT; deadline ${DEADLINE:-none}"
  if has prep; then step prep none $PY $K/prep.py $ARGS; r=$?; [ "$r" -ne 0 ] && return "$r"; fi
  if has pick_full; then soft pick_full gpu pick_step full || return 2; report_now; fi
  for s in served base; do
    if has mcqa_$s; then soft mcqa_$s gpu $PY $K/mcqa.py $ARGS --scorer $s --stop-file "$RUN/PAUSE" || return 2; fi
  done
  for t in v m_served m_base; do
    if has menus_$t; then soft menus_$t none $PY $K/menus.py $ARGS --tier $t || return 2; fi
    if has pick_$t && [ -f "$RUN/menus_$t.jsonl" ]; then soft pick_$t gpu pick_step $t || return 2; report_now; fi
  done
  if has report; then step report none $PY $K/report.py --run "$RUN"; r=$?; [ "$r" -ne 0 ] && return "$r"; fi
  return 0
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then      # sourced by the tests for its functions
  chain
  rc=$?
  status "finished, rc $rc"
  exit "$rc"
fi
