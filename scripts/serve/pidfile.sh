# Stop an endpoint only if it is still the process that was started. Sourced, not run.
#
# The endpoint scripts start vLLM in its own session (setsid) and stop it by signalling the
# process group its saved pid names. A pid alone goes stale: after a crash or a restart the
# number can belong to an unrelated job, and the stop would signal that job's whole group.
# So beside the pid file this keeps the process's start identity, the boot id and the start
# time (field 22 of /proc/<pid>/stat, clock ticks since boot), and a stop signals the group
# only while its leader still matches it.
#
# The leader can exit and leave workers behind. Then the group number proves nothing: once a
# group has no members its number can be given out again in the same boot, and what is left of
# the endpoint may run under another name (an engine worker's title is not "vllm serve"). So
# each endpoint is started with a mark of its own in its environment. Every process it starts
# inherits the mark, and a stop whose leader is gone signals exactly the processes that carry
# it. A pid file with neither a matching leader nor a mark is never acted on.
#
#   . scripts/serve/pidfile.sh
#   mark=$(pid_mark)
#   VIMBOT_ENDPOINT=$mark setsid some_server & pid_save $! "$OUT/server.pid" "$mark"
#   pid_stop "$OUT/server.pid" 10      # TERM what was started, KILL what is left of it after 10 s
#
# The pid file still holds only the pid, so `kill -0 "$(cat file)"` works as before.

pid_ident() {   # <pid>: "<boot id> <start ticks>", or status 1 once the process is gone
  local stat
  stat=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
  stat=${stat##*) }               # field 2, the command name, may hold spaces and parens
  # shellcheck disable=SC2086     # split on purpose: field 3 becomes $1, so field 22 is ${20}
  set -- $stat
  echo "$(cat /proc/sys/kernel/random/boot_id) ${20}"
}

pid_mark() {   # a new mark for one endpoint
  cat /proc/sys/kernel/random/uuid
}

pid_marked() {   # <mark>: the processes that carry it in their environment, one pid per line
  local p
  [ -n "$1" ] || return 0
  for p in /proc/[0-9]*; do
    # Another user's process cannot be read, so cannot be ours. The braces also silence the
    # shell's own error for the input it cannot open, which a 2> after the < would not.
    if { tr '\0' '\n' < "$p/environ"; } 2>/dev/null | grep -qxF "VIMBOT_ENDPOINT=$1"; then echo "${p#/proc/}"; fi
  done
}

pid_save() {   # <pid> <pid file> [mark]
  echo "$1" > "$2"
  pid_ident "$1" > "$2.start" || rm -f "$2.start"
  if [ -n "${3:-}" ]; then echo "$3" > "$2.mark"; else rm -f "$2.mark"; fi
}

pid_targets() {   # <pid> <start identity> [mark]: what a stop may signal, one argument per line
  local pid=$1 start=$2 mark=${3:-}
  [ -n "$start" ] || return 0
  if [ "$(pid_ident "$pid")" = "$start" ]; then
    printf '%s\n' "--" "-$pid"                       # the leader as started: its whole group
  elif [ ! -d "/proc/$pid" ] && [ "${start%% *}" = "$(cat /proc/sys/kernel/random/boot_id)" ]; then
    pid_marked "$mark"                               # the leader is gone: what still carries its mark
  fi
}

pid_stop() {   # <pid file> [grace s]: TERM what it started, then KILL what is left after the grace
  local file=$1 grace=${2:-10} pid start mark t=0 targets
  [ -f "$file" ] || return 0
  pid=$(cat "$file")
  start=$(cat "$file.start" 2>/dev/null || true)
  mark=$(cat "$file.mark" 2>/dev/null || true)
  mapfile -t targets < <(pid_targets "$pid" "$start" "$mark")
  if [ "${#targets[@]}" -eq 0 ]; then
    echo "$file: pid $pid is not a process this file started (it exited, or the machine restarted): nothing signalled"
    rm -f "$file" "$file.start" "$file.mark"
    return 0
  fi
  kill -TERM "${targets[@]}" 2>/dev/null || true
  while [ "$t" -lt "$grace" ]; do
    mapfile -t targets < <(pid_targets "$pid" "$start" "$mark")
    [ "${#targets[@]}" -eq 0 ] && break
    sleep 1; t=$((t + 1))
  done
  if [ "${#targets[@]}" -gt 0 ]; then kill -KILL "${targets[@]}" 2>/dev/null || true; fi
  rm -f "$file" "$file.start" "$file.mark"
  return 0
}
