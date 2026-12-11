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

# Starting one. A start used to save the new pid over the record of an endpoint still running,
# then take any answer on the port for its own: the old endpoint answered, the start said it was
# up, and the one record of the old endpoint was gone, so nothing could stop it. Now a start
# refuses while its record names a live endpoint or anything else holds the port, and counts as
# up only once the process it started listens on the port and serves the model it named.
#
#   ep_free "$OUT/server.pid" 8011 || exit 1              # before anything is started
#   mark=$(pid_mark)
#   VIMBOT_ENDPOINT=$mark setsid some_server & pid_save $! "$OUT/server.pid" "$mark"
#   ep_up "$OUT/server.pid" 8011 served-model-name 600 || exit 1
#
# EP_POLL is the wait between checks, in whole seconds (default 5).

ep_listening() {   # <port>: does anything listen on it?
  if command -v ss > /dev/null 2>&1; then
    [ -n "$(ss -ltnH "sport = :$1" 2>/dev/null)" ]
  else
    curl -s -o /dev/null --max-time 3 "http://127.0.0.1:$1/" 2>/dev/null
  fi
}

ep_owns() {   # <port> <mark>: does a process carrying the mark listen on the port?
  local p
  command -v ss > /dev/null 2>&1 || return 0          # no way to ask: the other checks stand alone
  for p in $(ss -ltnpH "sport = :$1" 2>/dev/null | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u); do
    if { tr '\0' '\n' < "/proc/$p/environ"; } 2>/dev/null | grep -qxF "VIMBOT_ENDPOINT=$2"; then return 0; fi
  done
  return 1
}

ep_free() {   # <pid file> <port>: may an endpoint be started here? Says why not.
  local file=$1 port=$2 pid start mark
  if [ -f "$file" ]; then
    pid=$(cat "$file"); start=$(cat "$file.start" 2>/dev/null || true); mark=$(cat "$file.mark" 2>/dev/null || true)
    if [ -n "$(pid_targets "$pid" "$start" "$mark")" ]; then
      echo "the endpoint $file started is still running (pid $pid): stop it first; its record is kept"
      return 1
    fi
  fi
  if ep_listening "$port"; then
    echo "port $port is in use by a process $file did not start: free it first"
    return 1
  fi
  return 0
}

ep_up() {   # <pid file> <port> <served model name> <seconds>: wait until what was started serves
  local file=$1 port=$2 name=$3 limit=$4 t=0 pid start mark poll=${EP_POLL:-5}
  pid=$(cat "$file"); start=$(cat "$file.start" 2>/dev/null || true); mark=$(cat "$file.mark" 2>/dev/null || true)
  while :; do
    if [ -z "$(pid_targets "$pid" "$start" "$mark")" ]; then
      echo "the endpoint $file started exited before it served"
      return 1
    fi
    if curl -sf --max-time 10 "http://127.0.0.1:$port/v1/models" 2>/dev/null | grep -qF "\"$name\"" \
        && ep_owns "$port" "$mark"; then
      return 0
    fi
    if [ "$t" -ge "$limit" ]; then
      echo "the endpoint $file started did not serve $name on port $port within $limit s"
      return 1
    fi
    sleep "$poll"; t=$((t + poll))
  done
}
