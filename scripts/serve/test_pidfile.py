"""Tests for scripts/serve/pidfile.sh, the stop every endpoint script uses: it signals a
process group only while the saved pid is still the process that was started there.

Run:  python3 -m pytest scripts/serve          (not collected by `pytest tests/`)

Real processes (sleep), no GPU and no vLLM.
"""
import os
import pathlib
import signal
import subprocess
import time

HERE = pathlib.Path(__file__).resolve().parent
HELPER = HERE / "pidfile.sh"


def bash(script, timeout=60):
    return subprocess.run(["bash", "-c", ". %s\n%s" % (HELPER, script)],
                          capture_output=True, text=True, timeout=timeout)


def alive(pid):
    """Running, not merely a zombie waiting to be reaped."""
    try:
        stat = pathlib.Path("/proc/%d/stat" % pid).read_text()
    except OSError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def group(pgid):
    out = subprocess.run(["pgrep", "-g", str(pgid)], capture_output=True, text=True).stdout
    return [int(x) for x in out.split()]


def boot_id():
    return pathlib.Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def _cleanup(pids):
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def test_a_group_it_started_is_stopped_whole(tmp_path):
    pidf = tmp_path / "server.pid"
    bash('setsid bash -c "sleep 60 & sleep 60" > /dev/null 2>&1 & pid_save $! %s; sleep 0.5' % pidf)
    pid = int(pidf.read_text())
    members = group(pid)
    try:
        assert alive(pid) and len(members) >= 2
        ident = (tmp_path / "server.pid.start").read_text().split()
        assert ident[0] == boot_id() and ident[1].isdigit()
        bash("pid_stop %s 5" % pidf)
        time.sleep(0.3)
        assert not [m for m in members if alive(m)]
        assert not pidf.exists() and not (tmp_path / "server.pid.start").exists()
    finally:
        _cleanup(members)


def test_a_pid_that_is_not_the_one_started_is_never_signalled(tmp_path):
    victim = subprocess.Popen(["sleep", "60"], start_new_session=True)      # an unrelated job's group
    try:
        pidf = tmp_path / "server.pid"
        pidf.write_text("%d\n" % victim.pid)
        (tmp_path / "server.pid.start").write_text("%s 1\n" % boot_id())   # a process started at another time
        assert "nothing signalled" in bash("pid_stop %s 2" % pidf).stdout
        assert victim.poll() is None and not pidf.exists()
        pidf.write_text("%d\n" % victim.pid)                                 # a pid file from before the identity
        assert "nothing signalled" in bash("pid_stop %s 2" % pidf).stdout
        assert victim.poll() is None and not pidf.exists()
        assert bash("pid_stop %s 2" % pidf).returncode == 0                  # no file: nothing to do
    finally:
        victim.kill()
        victim.wait()


def marked(mark):
    found = bash("pid_marked %s" % mark)
    # Another user's process (pid 1, unless this runs as root) cannot be read and cannot be
    # ours: the scan passes over it without a word.
    assert found.stderr == ""
    return [int(x) for x in found.stdout.split() if alive(int(x))]


def test_workers_whose_leader_exited_are_found_by_their_mark_whatever_they_are_called(tmp_path):
    """The fallback went by the group number and the words "vllm serve" in a command line.
    An engine worker is not called that, so it was left running, holding the card."""
    pidf = tmp_path / "server.pid"
    bash("""mark=$(pid_mark)
            VIMBOT_ENDPOINT=$mark setsid bash -c '(exec -a EngineCore sleep 60) & (exec -a helper sleep 60) & sleep 0.5' \
                > /dev/null 2>&1 & pid_save $! %s "$mark"
            VIMBOT_ENDPOINT=$(pid_mark) setsid sleep 60 > /dev/null 2>&1 & echo $! > %s; sleep 1.5"""
         % (pidf, tmp_path / "other.pid"))
    pid, other = int(pidf.read_text()), int((tmp_path / "other.pid").read_text())
    mark = (tmp_path / "server.pid.mark").read_text().strip()
    members = marked(mark)
    try:
        assert not alive(pid) and len(members) == 2                         # the leader is gone, two remain
        stopped = bash("pid_stop %s 2" % pidf)
        time.sleep(0.3)
        assert stopped.stderr == ""                                         # the scan's unreadable processes too
        assert not [m for m in members if alive(m)]                         # both, whatever their names
        assert alive(other)                                                 # another endpoint's process is not ours
        assert not pidf.exists() and not (tmp_path / "server.pid.mark").exists()
    finally:
        _cleanup(members + [other])


def test_a_leaderless_pid_file_without_a_mark_signals_nothing(tmp_path):
    """After the leader and the whole group are gone, the group number can be given out
    again in the same boot. Without a mark there is nothing to tell the two apart by."""
    pidf = tmp_path / "server.pid"
    bash("setsid bash -c 'sleep 60 & sleep 0.3' > /dev/null 2>&1 & pid_save $! %s; sleep 1" % pidf)
    pid = int(pidf.read_text())
    members = group(pid)
    try:
        assert not alive(pid) and len(members) == 1 and not (tmp_path / "server.pid.mark").exists()
        assert "nothing signalled" in bash("pid_stop %s 2" % pidf).stdout
        assert alive(members[0])
    finally:
        _cleanup(members)


def test_every_endpoint_script_saves_and_stops_through_the_helper():
    repo = HERE.parents[1]
    scripts = ["scripts/serve27b/serve27b.sh", "scripts/retr27b/serve.sh", "scripts/serve_pooled/serve_pooled.sh",
               "scripts/sys4b/serve4b.sh", "scripts/engine27b/run.sh", "scripts/think_label/run_served.sh"]
    for rel in scripts:
        src = (repo / rel).read_text(encoding="utf-8")
        assert ". scripts/serve/pidfile.sh" in src and "pid_save $!" in src and "pid_stop " in src, rel
        assert src.count("VIMBOT_ENDPOINT=$mark setsid conda run ") == src.count("mark=$(pid_mark)") >= 1, rel
        assert all(line.rstrip().endswith('"$mark"') for line in src.splitlines() if "pid_save $!" in line), rel
        assert "kill -- -" not in src and "kill -9 -- -" not in src and "echo $! >" not in src, rel
