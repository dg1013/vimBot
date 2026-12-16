"""Tests that the box the plugin's tests run Neovim in holds (scripts/nvim/box.py).

Run:  python3 -m pytest scripts/nvim

Each test has a Neovim inside the box reach for something it must not have, and
then looks from outside:
- it sees the plugin and its work folder, and nothing else of the repository or
  of the home folder;
- of a Neovim installed outside /usr it sees the executable and its runtime
  folders, and nothing of the folder they are in;
- it can write to its work folder and to nowhere on the machine;
- it has no network, no view of the machine's processes and none of the caller's
  environment;
- a command that does get run in a test, the accident the box is there for, can
  change the work folder and nothing else;
- a runaway is stopped: a file that grows, a loop that never ends, a loop that
  starts processes or opens files, a request for too much memory.

A probe never harms anything if the box should fail: all it tries is to create a
new, empty, uniquely named file, and the test removes any it finds.

The launcher (try_in_box.py) and the bridge are tested here too: the copy that
is edited keeps its contents whatever its name, and the tool server's log is
opened once, so a link put in its place inside the box leads nowhere. The last
tests are about the check itself: an old Neovim, or one without its runtime
files, is a reason to skip, and where Neovim was installed for these tests
(the workflow) a box that does not start fails the run.
"""
import os
import pathlib
import re
import shutil
import socket
import subprocess
import sys
import tempfile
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
    shared = [HERE, tmp_path] + [pathlib.Path(path) for path in box.editor_files(box.nvim())]
    leads = {p.relative_to(HOME).parts[0] for p in shared if HOME in p.parents}
    assert set(obs["home"]) <= leads
    assert obs["processes"] <= 4 and obs["hostname"] == "box"
    assert obs["env"] == {"canary": False, "home": str(tmp_path), "path": "/usr/bin:/bin", "user": False}


@needs_box
def test_of_a_neovim_in_a_home_folder_the_box_holds_its_own_files_and_nothing_beside_them(
        tmp_path, tmp_path_factory, monkeypatch):
    """A Neovim at ~/bin/nvim. Two folders up from that executable is the home folder itself,
    and a box that shared it would let whatever runs inside read every file in it."""
    asked = tmp_path / "asked"
    asked.mkdir()
    obs, _ = drive(asked, [], "obs.runtime = vim.env.VIMRUNTIME\nfinish()\n")
    runtime = pathlib.Path(obs["runtime"])                             # <somewhere>/share/nvim/runtime
    home = tmp_path_factory.mktemp("home")                             # not in the work folder, which is shared whole
    (home / "bin").mkdir()
    shutil.copy2(box.nvim(), home / "bin" / "nvim")
    (home / "bin" / "another-tool").write_text("#!/bin/sh\n")
    (home / "share" / "another-program").mkdir(parents=True)
    (home / "share" / "another-program" / "history.txt").write_text("private\n")
    (home / "share" / "nvim").symlink_to(runtime.parent, target_is_directory=True)
    (home / "notes.txt").write_text("private\n")
    monkeypatch.setenv("PATH", "%s%s%s" % (home / "bin", os.pathsep, os.environ["PATH"]))
    assert box.nvim() == str(home / "bin" / "nvim")
    work = tmp_path / "work"
    work.mkdir()
    obs, _ = drive(work, [], """
local function names(path)
  local ok, found = pcall(vim.fn.readdir, path)
  if not ok then return false end
  table.sort(found)
  return found
end
obs.editor = vim.v.progpath
obs.home, obs.bin, obs.share = names(P.home), names(P.home .. "/bin"), names(P.home .. "/share")
obs.notes = vim.uv.fs_stat(P.home .. "/notes.txt") ~= nil
obs.runtime = (pcall(require, "vim.ui"))
finish()
""", home=str(home))
    assert obs["editor"] == str(home / "bin" / "nvim")                 # it is this Neovim that ran
    assert obs["home"] == ["bin", "share"] and obs["notes"] is False   # the home folder's own files are not there
    assert obs["bin"] == ["nvim"] and obs["share"] == ["nvim"]         # nor what lies beside Neovim's
    assert obs["runtime"] is True                                      # and it still has what it needs


def tree(root, *paths):
    """Make these files, and these folders (a name that ends in a slash), under `root`."""
    for path in paths:
        target = root / path
        if path.endswith("/"):
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("")


ARCHIVE = "h/.local/opt/nvim-linux-x86_64"      # a release archive unpacked under the home folder


@pytest.mark.parametrize("made, editor, shared", [
    # the layout the workflow installs: only Neovim's own three paths, not the rest of the archive
    ([ARCHIVE + "/bin/nvim", ARCHIVE + "/share/nvim/runtime/", ARCHIVE + "/lib/nvim/parser/", ARCHIVE + "/share/man/",
      "h/.local/share/another-program/"],
     ARCHIVE + "/bin/nvim", [ARCHIVE + "/bin/nvim", ARCHIVE + "/share/nvim", ARCHIVE + "/lib/nvim"]),
    # installed with the home folder as its prefix
    (["h/bin/nvim", "h/share/nvim/runtime/", "h/lib/nvim/", "h/share/another-program/", "h/notes.txt"],
     "h/bin/nvim", ["h/bin/nvim", "h/share/nvim", "h/lib/nvim"]),
    # a lone executable in ~/bin, and one in ~/.local/bin, where programs keep their data
    (["h/bin/nvim", "h/notes.txt"], "h/bin/nvim", ["h/bin/nvim"]),
    (["h/.local/bin/nvim", "h/.local/share/another-program/"], "h/.local/bin/nvim", ["h/.local/bin/nvim"]),
    # not in a folder named bin: what lies beside it is not taken for its runtime
    (["h/nvim", "h/share/nvim/"], "h/nvim", ["h/nvim"]),
])
def test_of_a_neovim_outside_usr_only_the_executable_and_its_runtime_folders_are_shared(
        tmp_path, monkeypatch, made, editor, shared):
    tree(tmp_path, *made)
    editor = str(tmp_path / editor)
    want = [str(tmp_path / path) for path in shared]
    assert box.editor_files(editor) == want
    monkeypatch.setattr(box, "nvim", lambda: editor)
    line = box.command(["nvim"], "/work")
    read_only = [line[i + 1] for i, word in enumerate(line) if word == "--ro-bind"]
    assert [path for path in read_only if path.startswith(str(tmp_path))] == want
    for path in read_only:                               # the home folder is not shared, nor a folder it is in
        assert pathlib.Path(path) not in (tmp_path / "h" / "a-file").parents


@pytest.mark.parametrize("editor", ["/usr/bin/nvim", "/usr/local/bin/nvim"])
def test_a_neovim_under_usr_needs_nothing_more_in_the_box(monkeypatch, editor):
    assert box.editor_files(editor) == [] and box.editor_files(None) == []
    monkeypatch.setattr(box, "nvim", lambda: None)
    without = box.command(["nvim"], "/work")
    monkeypatch.setattr(box, "nvim", lambda: editor)
    assert box.command(["nvim"], "/work") == without    # /usr is in the box already, and nothing is added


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
        at = line.index(box.nvim(), line.index("--")) + 1       # after the box's own words, which name it too
        line[at:at] = ["--headless", "-c", "lua dofile([==[%s]==])" % driver]
        subprocess.run(line, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    assert "bwrap" in line and "--unshare-net" in line
    assert (work / "obs.txt").read_text() == "g/^$/d"                  # the answer crossed the wall
    asked = [json.loads(m) for m in log.read_text(encoding="utf-8").splitlines()]
    assert asked[-1]["params"]["arguments"]["buffer"] == "milk\n\neggs\n"
    assert copy.read_text() == original.read_text() == "milk\n\neggs\n"  # nothing ran, nothing changed
    assert not pathlib.Path(link.folder).exists()                      # the socket's folder is gone


# A stand-in server that writes a line to its standard error on starting, as the real one does.
NOISY_SERVER = ("import runpy, sys; sys.stderr.write('the server started\\n'); sys.stderr.flush(); "
                "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")


@needs_box
@pytest.mark.parametrize("name", ["init.lua", "server.log"])
def test_a_file_named_like_one_of_the_launchers_own_opens_with_its_own_contents(tmp_path, name):
    """The launcher keeps an init.lua and a server.log in the work folder. A copy put beside them
    under the same name was that file: a file called init.lua opened showing the launcher's
    settings, and one called server.log would have had the server's errors added to it."""
    import json
    import bridge
    import try_in_box
    text = "-- settings of my own\nvim.opt.number = true\n"
    original = tmp_path / "mine" / name
    original.parent.mkdir()
    original.write_text(text, encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    copy = try_in_box.prepare(str(original), work)
    script, asked = tmp_path / "script.json", tmp_path / "asked.jsonl"
    script.write_text(json.dumps({"results": []}), encoding="utf-8")
    driver = work / "driver.lua"
    driver.write_text("""
local timer, waited = vim.uv.new_timer(), 0
timer:start(10, 10, vim.schedule_wrap(function()
  waited = waited + 10
  if require("vimbot.client").status().ready or waited > 5000 then    -- the server has started
    local f = assert(io.open("obs.json", "w"))
    f:write(vim.json.encode({ buffer = vim.api.nvim_buf_get_lines(0, 0, -1, false),
                              name = vim.api.nvim_buf_get_name(0), command = vim.fn.exists(":VimBot"),
                              ready = require("vimbot.client").status().ready }))
    f:close()
    os.exit(0)
  end
end))
""", encoding="utf-8")
    server = [sys.executable, "-c", NOISY_SERVER, str(HERE / "fake_server.py"), str(script), str(asked)]
    with bridge.Bridge(server, log=str(work / "server.log")) as link:          # as the launcher makes it
        line = try_in_box.editor_command(work, copy, link.path, link.folder, max_lines=19)
        at = line.index(box.nvim(), line.index("--")) + 1       # after the box's own words, which name it too
        line[at:at] = ["--headless", "-c", "lua dofile([==[%s]==])" % driver]
        subprocess.run(line, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    obs = json.loads((work / "obs.json").read_text(encoding="utf-8"))
    assert obs["name"] == str(copy) and obs["buffer"] == text.splitlines()     # the file, as it was written
    assert copy.read_text(encoding="utf-8") == original.read_text(encoding="utf-8") == text
    assert obs["command"] == 2 and obs["ready"] is True                # with the launcher's settings in force
    assert 'require("vimbot")' in (work / "init.lua").read_text(encoding="utf-8")
    assert (work / "server.log").read_text() == "the server started\n"
    assert copy == work / try_in_box.COPY_FOLDER / name and [p.name for p in copy.parent.iterdir()] == [name]


def test_the_sample_text_gets_a_folder_of_its_own_too(tmp_path):
    import try_in_box
    copy = try_in_box.prepare(None, tmp_path)
    assert copy == tmp_path / try_in_box.COPY_FOLDER / "sample.txt" and copy.read_text() == try_in_box.SAMPLE
    assert sorted(p.name for p in tmp_path.iterdir()) == [try_in_box.COPY_FOLDER]


# A server for the bridge's own tests: a line on its standard error, then one on its standard
# output, which the bridge passes on. Whoever has read the second knows the first was written.
TALKATIVE = ("import sys; sys.stderr.write('the server started\\n'); sys.stderr.flush(); "
             "sys.stdout.write('ready\\n'); sys.stdout.flush(); sys.stdin.read()")


def one_connection(path):
    """Connect to the bridge as the box's side does, wait for the server's first line, and leave."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as link:
        link.settimeout(30)
        link.connect(path)
        assert link.recv(64) == b"ready\n"


def test_the_servers_log_is_opened_once_and_never_again_by_its_name(tmp_path):
    """The log lies in a folder the box can write to. Opened by its name for every connection,
    a link put in its place from inside the box sent the next server's errors to whatever file
    the link named: written from outside the box, with everything the caller may write."""
    import bridge
    folder = tmp_path / "work"
    folder.mkdir()
    mine = tmp_path / "mine.txt"                         # stands for any file of the caller's
    mine.write_text("mine\n")
    log = folder / "server.log"
    with bridge.Bridge([sys.executable, "-c", TALKATIVE], log=str(log)) as link:
        one_connection(link.path)
        log.rename(folder / "moved.log")                 # what a command in the box can do:
        log.symlink_to(mine)                             # the log's name now leads out of the folder
        one_connection(link.path)
    assert mine.read_text() == "mine\n"                  # nothing went through the link
    assert (folder / "moved.log").read_text() == "the server started\n" * 2    # both servers wrote to the one file
    assert not pathlib.Path(link.folder).exists()


def test_a_log_whose_name_is_already_a_link_is_refused(tmp_path):
    import bridge
    mine = tmp_path / "mine.txt"
    mine.write_text("mine\n")
    (tmp_path / "server.log").symlink_to(mine)
    before = set(pathlib.Path(tempfile.gettempdir()).glob("vimbot-*"))
    with pytest.raises(OSError):
        bridge.Bridge([sys.executable, "-c", TALKATIVE], log=str(tmp_path / "server.log"))
    assert mine.read_text() == "mine\n"
    assert set(pathlib.Path(tempfile.gettempdir()).glob("vimbot-*")) == before      # and no socket was left behind


def test_a_bridge_that_is_closed_starts_no_more_servers(tmp_path):
    """Once closed, the log's descriptor is gone and its number may belong to another file."""
    import bridge
    link = bridge.Bridge([sys.executable, "-c", TALKATIVE], log=str(tmp_path / "server.log"))
    link.close()
    ours, theirs = socket.socketpair()
    with ours, theirs:
        link._serve(theirs)                              # a connection that was accepted just before the close
    assert link._servers == [] and (tmp_path / "server.log").read_text() == ""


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


class Ran:
    """What subprocess.run returns, for a Neovim that is not there to be started."""

    def __init__(self, stdout="", stderr="", returncode=0):
        self.stdout, self.stderr, self.returncode = stdout, stderr, returncode


@pytest.mark.parametrize("ran, reason, version", [
    (Ran("NVIM 0.13.0 runtime=true\n"), None, "0.13.0"),
    (Ran("NVIM 0.10.0 runtime=true\n"), None, "0.10.0"),
    # the packaged Neovim of an older release: a reason to skip, where the tests would otherwise fail one by one
    (Ran("NVIM 0.6.1 runtime=true\n"), "Neovim 0.10 or later is needed, and /opt/n/bin/nvim is 0.6.1", "0.6.1"),
    # an executable that came without its runtime files, or whose files the box does not hold
    (Ran("NVIM 0.13.0 runtime=false\n"), "Neovim 0.13.0 started in the box without its runtime files", "0.13.0"),
    (Ran("", "bwrap: No permissions to create new namespace", 1),
     "the box could not be started: bwrap: No permissions to create new namespace", None),
    (Ran("", "", 137), "the box could not be started: exit 137", None),
])
def test_what_started_in_the_box_decides_whether_it_can_be_used(monkeypatch, ran, reason, version):
    monkeypatch.setattr(shutil, "which", lambda name: "/opt/n/bin/nvim" if name == "nvim" else "/usr/bin/" + name)
    monkeypatch.setattr(box.subprocess, "run", lambda *args, **kwargs: ran)
    said, started = box.start()
    assert started == version
    assert said is None if reason is None else said.startswith(reason)


def test_the_check_ends_with_status_1_and_the_reason_when_the_box_cannot_be_used(monkeypatch, capsys):
    """For the workflow, which installs Neovim itself: there the tests' skipping is not an answer."""
    monkeypatch.setattr(box, "start", lambda: ("Neovim is not installed", None))
    assert box.main() == 1
    assert capsys.readouterr().err == "the plugin's box cannot be used here: Neovim is not installed\n"
    monkeypatch.setattr(box, "start", lambda: (None, "0.13.0"))
    monkeypatch.setattr(box, "nvim", lambda: "/opt/n/bin/nvim")
    assert box.main() == 0
    assert capsys.readouterr().out == "Neovim 0.13.0 starts in the plugin's box: /opt/n/bin/nvim\n"


@needs_box
def test_the_check_run_as_the_workflow_runs_it():
    run = subprocess.run([sys.executable, str(HERE / "box.py")], stdin=subprocess.DEVNULL,
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0 and run.stderr == ""
    assert re.fullmatch(r"Neovim \d+\.\d+\.\d+ starts in the plugin's box: %s\n" % re.escape(box.nvim()), run.stdout)


def test_the_workflow_starts_neovim_in_the_box_before_it_runs_the_tests():
    """The workflow installs Neovim for these tests, so there a box that does not start has to
    fail the run. Left to the tests it is fifty skips, and a run that reports nothing wrong."""
    yaml = pytest.importorskip("yaml")
    workflow = REPO / ".github" / "workflows" / "tests.yml"
    if not workflow.exists():
        pytest.skip("this copy has no workflow")
    steps = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["tests"]["steps"]
    runs = [step.get("run", "") for step in steps]
    installed = next(i for i, run in enumerate(runs) if "nvim-linux-x86_64" in run)
    checked = next(i for i, run in enumerate(runs) if "scripts/nvim/box.py" in run)
    tested = next(i for i, run in enumerate(runs) if "scripts/run_tests.py" in run)
    assert installed < checked < tested
    assert runs[checked].split() == ["python", "scripts/nvim/box.py"]      # nothing that could hide its status
