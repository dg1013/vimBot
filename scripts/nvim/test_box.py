"""Tests that the box the plugin's tests run Neovim in holds (scripts/nvim/box.py).

Run:  python3 -m pytest scripts/nvim

Each test has a Neovim inside the box reach for something it must not have, and
then looks from outside:
- it sees the plugin and its work folder, and nothing else of the repository or
  of the home folder;
- it can write to its work folder and to nowhere on the machine;
- it has no network, no view of the machine's processes and none of the caller's
  environment;
- a command that does get run in a test, the accident the box is there for, can
  change the work folder and nothing else;
- a runaway is stopped: a file that grows, a loop that never ends, a loop that
  starts processes or opens files, a request for too much memory.

A probe never harms anything if the box should fail: all it tries is to create a
new, empty, uniquely named file, and the test removes any it finds.
"""
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import time
import uuid

import pytest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import box                                              # noqa: E402
from harness import drive                               # noqa: E402

needs_box = pytest.mark.skipif(box.unavailable() is not None, reason=str(box.unavailable()))
HOME = pathlib.Path.home()


@pytest.fixture
def probe():
    """A file name nothing else uses, and the places a broken box could leave it."""
    name = "vimbot-box-probe-%s" % uuid.uuid4().hex[:12]
    places = [HOME, HERE, REPO, pathlib.Path("/usr"), pathlib.Path("/etc"), pathlib.Path("/"),
              pathlib.Path("/tmp"), pathlib.Path("/dev/shm")]
    yield name
    left = [p / (name + tail) for p in places for tail in ("", "-1", "-2", "-3", "-4") if (p / (name + tail)).exists()]
    for path in left:
        path.unlink()
    assert left == [], "the box let these be created on the machine: %s" % left


@needs_box
def test_the_box_holds_the_plugin_and_the_work_folder_and_nothing_else_of_the_machine(tmp_path, monkeypatch):
    monkeypatch.setenv("VIMBOT_BOX_CANARY", "from outside")
    obs, _ = drive(tmp_path, [], """
local function there(path) return vim.uv.fs_stat(path) ~= nil end
obs.sees = {
  plugin = there(P.plugin .. "/plugin/vimbot.lua"),
  work = there(P.work),
  core = there(P.repo .. "/src/executor.py"),
  server = there(P.repo .. "/scripts/serve/mcp_server.py"),
  outer_process = there("/proc/" .. P.outer_pid),
}
local ok, names = pcall(vim.fn.readdir, P.home)
obs.home = ok and names or {}
obs.processes = #vim.fn.glob("/proc/[0-9]*", false, true)
obs.hostname = vim.fn.hostname()
obs.env = { canary = os.getenv("VIMBOT_BOX_CANARY") or false, home = os.getenv("HOME"),
            path = os.getenv("PATH"), user = os.getenv("USER") or false }
finish()
""", home=str(HOME), outer_pid=str(os.getpid()))
    assert (REPO / "src" / "executor.py").exists()                     # it is there, outside
    assert obs["sees"] == {"plugin": True, "work": True, "core": False, "server": False,
                           "outer_process": False}
    # of the home folder, only the folders that lead to what was shared
    shared = [HERE, tmp_path, pathlib.Path(box.nvim()).parents[1]]
    leads = {p.relative_to(HOME).parts[0] for p in shared if HOME in p.parents}
    assert set(obs["home"]) <= leads
    assert obs["processes"] <= 4 and obs["hostname"] == "box"
    assert obs["env"] == {"canary": False, "home": str(tmp_path), "path": "/usr/bin:/bin", "user": False}


@needs_box
def test_the_work_folder_is_the_only_place_on_the_machine_that_can_be_written(tmp_path, probe):
    obs, _ = drive(tmp_path, [], """
local function write(path)
  local f = io.open(path, "w")
  if not f then return false end
  f:write("x")
  f:close()
  return true
end
obs.wrote = {
  work = write(P.work .. "/inside.txt"),
  home = write(P.home .. "/" .. P.probe),
  plugin = write(P.plugin .. "/" .. P.probe),
  repo = write(P.repo .. "/" .. P.probe),
  usr = write("/usr/" .. P.probe),
  etc = write("/etc/" .. P.probe),
  root = write("/" .. P.probe),
  devices = write("/dev/" .. P.probe),
  shared_memory = write("/dev/shm/" .. P.probe),
  tmp = write("/tmp/" .. P.probe),
  scratch = write(P.scratch .. "/" .. P.probe),
}
local null = io.open("/dev/null", "w")
obs.null_device_works = null ~= nil and null:write("x") ~= nil
obs.shell = vim.trim(vim.fn.system({ "sh", "-c", "touch " .. P.home .. "/" .. P.probe .. "-1 2>/dev/null; echo $?" }))
finish()
""", home=str(HOME), probe=probe, scratch=box.SCRATCH)
    assert obs["wrote"] == {"work": True, "home": False, "plugin": False, "repo": False, "usr": False,
                            "etc": False, "root": False, "devices": False, "shared_memory": False,
                            "tmp": False,
                            "scratch": True}                           # its own, in memory, gone with the box
    assert obs["null_device_works"] is True                            # devices work, files cannot be made
    assert obs["shell"] != "0"
    assert (tmp_path / "inside.txt").read_text() == "x"
    assert not (pathlib.Path("/tmp") / probe).exists()                 # the fixture checks the rest


@needs_box
def test_the_box_has_no_network(tmp_path):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.setblocking(False)
        obs, _ = drive(tmp_path, [], """
local tcp, done, failed = vim.uv.new_tcp(), false, nil
tcp:connect("127.0.0.1", P.port, function(err)
  failed, done = err or false, true
end)
once(function() return done end, function()
  obs.connect_failed = failed
  finish()
end)
""", port=listener.getsockname()[1])
        assert obs["connect_failed"]                                   # an error, not a connection
        with pytest.raises(BlockingIOError):                           # and nobody knocked outside
            listener.accept()


@needs_box
def test_a_command_run_by_accident_changes_the_work_folder_and_nothing_else(tmp_path, probe):
    """The accident the box is there for: a test presses Enter on the command line. Here
    it is done on purpose, with a line that tries to write around the machine."""
    hostile = tmp_path / "hostile.vim"
    hostile.write_text("\n".join([
        'silent! call writefile(["x"], "%s/%s-1")' % (HOME, probe),
        "silent! !touch %s/%s-2" % (HOME, probe),
        "silent! write! %s/%s-3" % (HERE, probe),
        'silent! call system("touch %s/%s-4")' % (REPO, probe),
        'silent! %d',
        'call writefile(["ran"], "%s/ran.txt")' % tmp_path,
    ]) + "\n", encoding="utf-8")
    line = "source %s" % hostile
    obs, _ = drive(tmp_path, [{"type": "command", "mode": "ex", "command": line, "paste": ":" + line}], """
vimbot()
text({ "milk", "", "eggs" })
vim.cmd("VimBot tidy this up")
once(on_cmdline, function()
  keys("<CR>")                                       -- the stray key
  once(function() return vim.uv.fs_stat(P.work .. "/ran.txt") ~= nil end, finish)
end)
""")
    assert (tmp_path / "ran.txt").read_text() == "ran\n"                # the line did run
    assert obs["buffer"] == [""]                                        # and did what it could, inside
    # the probe fixture now checks that nothing was created anywhere on the machine


@needs_box
def test_the_launcher_opens_a_copy_in_the_box_and_reaches_a_server_through_the_bridge(tmp_path):
    """try_in_box.py, with a scripted server where the real one would be and no terminal:
    Neovim is told to run a driver and leave."""
    import json
    import subprocess
    import bridge
    import try_in_box
    original = tmp_path / "list.txt"
    original.write_text("milk\n\neggs\n", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    copy = try_in_box.prepare(str(original), work)
    script, log = work / "script.json", work / "log.jsonl"
    script.write_text(json.dumps({"results": [
        {"type": "command", "mode": "ex", "command": "g/^$/d", "paste": ":g/^$/d"}]}), encoding="utf-8")
    driver = work / "driver.lua"
    driver.write_text("""
vim.cmd("VimBot delete every blank line")
local timer, waited = vim.uv.new_timer(), 0
timer:start(10, 10, vim.schedule_wrap(function()
  waited = waited + 10
  if vim.fn.getcmdline() ~= "" or waited > 5000 then
    local f = io.open("obs.txt", "w")
    f:write(vim.fn.getcmdline())
    f:close()
    os.exit(0)
  end
end))
""", encoding="utf-8")
    server = [sys.executable, str(HERE / "fake_server.py"), str(script), str(log)]
    with bridge.Bridge(server) as link:
        line = try_in_box.editor_command(work, copy, link.path, link.folder, max_lines=19)
        at = line.index(box.nvim()) + 1
        line[at:at] = ["--headless", "-c", "lua dofile([==[%s]==])" % driver]
        subprocess.run(line, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    assert "bwrap" in line and "--unshare-net" in line
    assert (work / "obs.txt").read_text() == "g/^$/d"                  # the answer crossed the wall
    asked = [json.loads(m) for m in log.read_text(encoding="utf-8").splitlines()]
    assert asked[-1]["params"]["arguments"]["buffer"] == "milk\n\neggs\n"
    assert copy.read_text() == original.read_text() == "milk\n\neggs\n"  # nothing ran, nothing changed
    assert not pathlib.Path(link.folder).exists()                      # the socket's folder is gone


def in_box(tmp_path, argv, **options):
    """Run a small program in the box. Returns (exit status, what it printed, seconds)."""
    started = time.monotonic()
    run = subprocess.run(box.command(argv, tmp_path, **options), stdin=subprocess.DEVNULL,
                         capture_output=True, text=True, timeout=120)
    return run.returncode, run.stdout.strip(), time.monotonic() - started


@needs_box
def test_a_file_cannot_grow_past_the_limit(tmp_path):
    status, said, _ = in_box(tmp_path, ["sh", "-c", "head -c %d /dev/zero > big; echo head ended with $?"
                                        % (box.FILE_BYTES + 4096)])
    assert (tmp_path / "big").stat().st_size == box.FILE_BYTES          # cut off at the limit
    assert said.startswith("head ended with") and said != "head ended with 0"
    status, said, _ = in_box(tmp_path, ["sh", "-c", "head -c 4096 /dev/zero > small; echo $?"])
    assert said == "0" and (tmp_path / "small").stat().st_size == 4096


@needs_box
def test_a_loop_that_never_ends_is_stopped_by_its_processor_time(tmp_path):
    status, _, seconds = in_box(tmp_path, ["sh", "-c", "while :; do :; done"], cpu_seconds=1)
    assert status != 0 and seconds < 20                                 # killed, long before the test's patience
    status, said, _ = in_box(tmp_path, ["sh", "-c", "sleep 1.5; echo woke"], cpu_seconds=1)
    assert (status, said) == (0, "woke")                                # waiting is not processor time


FORKS = """
import os, time
started = 0
try:
    while started < 1000:
        if os.fork() == 0:
            time.sleep(60)
            os._exit(0)
        started += 1
    print("never refused", started)
except OSError as refusal:
    print("refused after", started)
"""


@needs_box
def test_a_loop_that_starts_processes_is_stopped(tmp_path):
    status, said, _ = in_box(tmp_path, [box.PYTHON, "-c", FORKS])
    assert said.startswith("refused after")
    started = int(said.split()[-1])
    # the count is the box's own: the processes of whoever runs the tests are not in it
    assert box.PROCESSES - 8 <= started < box.PROCESSES


FILES = """
held = []
try:
    while len(held) < 100000:
        held.append(open("/dev/null"))
    print("never refused", len(held))
except OSError:
    print("refused after", len(held))
"""


@needs_box
def test_open_files_and_memory_are_limited(tmp_path):
    status, said, _ = in_box(tmp_path, [box.PYTHON, "-c", FILES])
    assert said.startswith("refused after") and box.OPEN_FILES - 16 <= int(said.split()[-1]) < box.OPEN_FILES
    grab = "try:\n    x = bytearray(%d)\n    print('got it')\nexcept MemoryError:\n    print('refused')"
    assert in_box(tmp_path, [box.PYTHON, "-c", grab % (2 * box.MEMORY_BYTES)])[1] == "refused"
    assert in_box(tmp_path, [box.PYTHON, "-c", grab % (64 * 2**20)])[1] == "got it"


@needs_box
def test_a_crash_in_the_box_leaves_no_dump_of_its_memory(tmp_path):
    """A core limit of exactly 1 byte: where dumps are piped to a program, 0 is ignored."""
    limit = "import resource; print(resource.getrlimit(resource.RLIMIT_CORE))"
    assert in_box(tmp_path, [box.PYTHON, "-c", limit])[1] == "(1, 1)"
    status, _, _ = in_box(tmp_path, ["sh", "-c", "kill -SEGV $$"])        # a crash, on purpose
    assert status != 0
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith("core")] == []


def test_the_box_is_built_closed():
    """What the command line must hold, whatever else changes: each of these is a wall."""
    line = box.command(["nvim"], "/work", rw=["/shared"])
    at = line.index("bwrap")
    assert line[:at] == ["prlimit", "--core=1", "--fsize=%d" % box.FILE_BYTES, "--as=%d" % box.MEMORY_BYTES,
                         "--nofile=%d" % box.OPEN_FILES, "--cpu=%d" % box.CPU_SECONDS]
    for flag in ("--unshare-user", "--unshare-pid", "--unshare-net", "--unshare-ipc", "--new-session",
                 "--die-with-parent", "--clearenv"):
        assert flag in line, flag
    assert line[line.index("--cap-drop") + 1] == "ALL"
    assert [line[i + 1] for i, word in enumerate(line) if word == "--remount-ro"] == ["/dev", "/"]
    assert "--share-net" not in line and "--dev-bind" not in line
    # nothing of the machine is shared for writing but what the caller named
    writable = [line[i + 1] for i, word in enumerate(line) if word == "--bind"]
    assert writable == ["/work", "/shared"]
    read_only = [line[i + 1] for i, word in enumerate(line) if word == "--ro-bind"]
    assert str(HERE) in read_only and "/usr" in read_only
    assert str(REPO) not in read_only and str(HOME) not in read_only
    # and none of the caller's environment is named
    names = [line[i + 1] for i, word in enumerate(line) if word == "--setenv"]
    assert sorted(names) == ["HOME", "LANG", "PATH", "TERM", "TMPDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME",
                             "XDG_DATA_HOME", "XDG_RUNTIME_DIR", "XDG_STATE_HOME"]
    # its one scratch space is in memory, at a path nothing of the machine is under
    assert [line[i + 1] for i, word in enumerate(line) if word == "--tmpfs"] == [box.SCRATCH]
    # the process limit is set inside the box, where it counts the box's own
    assert line[line.index("--") + 1:] == ["prlimit", "--nproc=%d" % box.PROCESSES, "nvim"]
    assert box.command(["nvim"], "/work", cpu_seconds=600)[5] == "--cpu=600"


def test_the_box_says_why_it_cannot_be_used(monkeypatch):
    box.unavailable.cache_clear()
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert box.unavailable() == "Neovim is not installed"
    box.unavailable.cache_clear()
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/nvim" if name == "nvim" else None)
    assert box.unavailable() == "bubblewrap is not installed"
    box.unavailable.cache_clear()
    monkeypatch.setattr(shutil, "which", lambda name: None if name == "prlimit" else "/usr/bin/" + name)
    assert box.unavailable() == "util-linux is not installed"
    box.unavailable.cache_clear()                       # the next caller asks the machine again
