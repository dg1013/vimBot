#!/usr/bin/env bash
# KnowNo on the trained 27B, in one detached driver, by rules fixed before the run.
# scripts/knowno27b/k27.py lists what differs from the 4B's run.
#
#   prep            CPU       each row's options and their truth, from the trained 27B's samples on disk
#   mcqa_smoke      27B, NF4  the letter scorer on 8 rows of each split, in $RUN/smoke: that the 27B loads, scores
#                             and fits the card, before the long stages. The report never reads that folder
#   pick_full       9B, NF4   the simulated picker on every row's full menu
#   menus_v         CPU       the menus the verifier-scored system shows at each level, not yet picked from
#   pick_v          9B, NF4   the picker on those
#   mcqa_served     27B, NF4  KnowNo's own score: the trained 27B's probability for each lettered option
#   menus_m_served  CPU       the same menus for the system scored by the 27B's letters
#   pick_m_served   9B, NF4
#   report          CPU       report.md, report.json; also rebuilt after every picker stage, so one always exists
#
# The stages' programs are scripts/knowno's, entered through this folder's wrappers so that they read the 27B's
# names, and the picker's as it is. The waiting and retrying are scripts/knowno/run.sh's too (sourced below, which
# sources scripts/serve27b/run.sh): nothing starts on a busy card, a stage that dies is retried, a stage already
# done is skipped (so a relaunch resumes), and a failed stage does not hold the stages after it. The letter score
# comes after the verifier's menus are picked from, so a fault in the one new stage cannot delay the rest.
#
#   setsid nohup bash scripts/knowno27b/run.sh > /dev/null 2>&1 < /dev/null &      # progress: $RUN/status.txt
#   touch runs/knowno27b_2026-11-14/PAUSE      # stops after the batch in flight and frees the card
#   rm -f runs/knowno27b_2026-11-14/PAUSE; setsid nohup bash scripts/knowno27b/run.sh > /dev/null 2>&1 < /dev/null &
#
# Never edit this file while it runs: bash reads it as it goes.
set -uo pipefail
RUN=${RUN:-runs/knowno27b_2026-11-14}
STEPS=${STEPS:-"prep mcqa_smoke pick_full menus_v pick_v mcqa_served menus_m_served pick_m_served report"}
SELF27=$(readlink -f "${BASH_SOURCE[0]}")
source "$(dirname "$SELF27")/../knowno/run.sh"      # its functions; its own chain runs only when it is the script
K27=scripts/knowno27b

report_now() {
  if $PY $K27/report27.py --run "$RUN" > "$RUN/report.log" 2>&1; then
    status "report: rebuilt ($(tail -1 "$RUN/report.log" | cut -c1-120))"
  else
    status "report: failed ($(tail -1 "$RUN/report.log" | cut -c1-120))"
  fi
}

smoke_step() {   # 8 rows of each split, in a folder of their own
  mkdir -p "$RUN/smoke" && $PY $K27/prep27.py --run "$RUN/smoke" --limit 8 \
    && $PY $K27/mcqa27.py --run "$RUN/smoke" --limit 8
}

chain27() {
  local r t
  status "start: steps $STEPS; limit $LIMIT; deadline ${DEADLINE:-none}"
  if has prep; then step prep none $PY $K27/prep27.py $ARGS; r=$?; [ "$r" -ne 0 ] && return "$r"; fi
  if has mcqa_smoke; then soft mcqa_smoke gpu smoke_step || return 2; fi
  if has pick_full; then soft pick_full gpu pick_step full || return 2; report_now; fi
  if has menus_v; then soft menus_v none $PY $K27/menus27.py $ARGS --tier v || return 2; fi
  if has pick_v && [ -f "$RUN/menus_v.jsonl" ]; then soft pick_v gpu pick_step v || return 2; report_now; fi
  if has mcqa_served; then soft mcqa_served gpu $PY $K27/mcqa27.py $ARGS --stop-file "$RUN/PAUSE" || return 2; fi
  if has menus_m_served; then soft menus_m_served none $PY $K27/menus27.py $ARGS --tier m_served || return 2; fi
  if has pick_m_served && [ -f "$RUN/menus_m_served.jsonl" ]; then
    soft pick_m_served gpu pick_step m_served || return 2; report_now
  fi
  if has report; then step report none $PY $K27/report27.py --run "$RUN"; r=$?; [ "$r" -ne 0 ] && return "$r"; fi
  return 0
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then      # sourced by the tests for its functions
  chain27
  rc=$?
  status "finished, rc $rc"
  exit "$rc"
fi
