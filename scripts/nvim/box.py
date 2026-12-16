"""The box the plugin's tests run Neovim in.

A test of an editor plugin drives a real editor, and an editor runs commands. One
stray key in a test and the text on the command line is executed, with everything
the person running the tests is allowed to do. So Neovim is never started on the
machine itself here. It runs in a bubblewrap box that holds

    /usr                    read-only: the system's programs and libraries
    Neovim's own folder     read-only, when it is not under /usr
    this folder             read-only: the plugin and the stand-in server
    one work folder         the only place on the machine that can be written to

and nothing else. There is no home folder, no other part of the repository, no
network, no view of the machine's processes and none of the caller's environment.
Every path keeps the name it has outside, so a path means the same on both sides.
What a command does in there, it does to the work folder.

What runs in the box is also limited in what it may use up: the size of a file,
memory, open files, processor time, and the number of processes. Those stop a
runaway, such as a loop that writes or forks without end. They do not bound the
total: many files of the allowed size still fill a disk.

This is a box against commands, not against a hostile program: it has no system
call filter. The box the model's commands are checked in (src/sandbox.py) is the
hardened one, and this file does not touch it.

    command(argv, work)     the command line that runs argv in the box
    unavailable()           why the box cannot be used here, or None
"""
import functools
import os
import pathlib
import shutil
import subprocess

HERE = pathlib.Path(__file__).resolve().parent

# The interpreter inside the box, for the stand-in server and the bridge. Both use
# the standard library only, so the system's own Python will do.
PYTHON = "/usr/bin/python3"

# The box's own scratch space: held in memory, and gone with the box. It is not
# /tmp on purpose. A work folder often lives under /tmp, and with a scratch /tmp
# every folder on the way to it could be written to inside the box. Nothing would
# reach the machine, but a path of the machine must not even look writable.
SCRATCH = "/run"

# What a program in the box is told about its surroundings. Nothing of the caller's.
ENV = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "TERM": "dumb",
       "TMPDIR": SCRATCH, "XDG_RUNTIME_DIR": SCRATCH}

# What a process in the box may use. Neovim with the plugin needs a small part of
# each: about 15 MiB of memory, 13 open files and a handful of processes.
FILE_BYTES = 16 * 2**20     # the largest file it can write
MEMORY_BYTES = 2**30        # of address space
OPEN_FILES = 256
CPU_SECONDS = 60            # of processor time, not of waiting
PROCESSES = 64              # processes and threads, all of the box's together

_ROOT_LINKS = ("bin", "sbin", "lib", "lib32", "lib64", "libx32")


def nvim():
    """The real path of the Neovim on PATH, or None."""
    found = shutil.which("nvim")
    return os.path.realpath(found) if found else None


def _under(path, folder):
    return os.path.commonpath([path, folder]) == folder


def command(argv, work, rw=(), env=None, terminal=False, cpu_seconds=CPU_SECONDS):
    """The command line that runs `argv` in the box, with `work` as its one writable folder.

    `rw` names more folders to share for writing, for a test that must (a socket's
    folder). `env` adds to ENV. `terminal` is for a person at a terminal: it passes
    the terminal's type on. `cpu_seconds` is the processor time each process may use.

    The box is always cut off from the caller's terminal session (--new-session).
    Left in it, a program inside could push keystrokes into that terminal, to be
    read by the shell once the box has gone."""
    work = str(work)
    # These limits are set before the box is made and hold for everything in it.
    # A core limit of 1, not 0: where crash dumps are piped to a program, as on WSL,
    # the kernel ignores 0, and the dump of a crashed editor would hold its text.
    limits = ["prlimit", "--core=1", "--fsize=%d" % FILE_BYTES, "--as=%d" % MEMORY_BYTES,
              "--nofile=%d" % OPEN_FILES, "--cpu=%d" % cpu_seconds]
    box = ["bwrap",
           "--unshare-user", "--unshare-pid", "--unshare-uts", "--unshare-cgroup",
           "--unshare-net", "--unshare-ipc", "--hostname", "box",
           "--ro-bind", "/usr", "/usr"]
    for name in _ROOT_LINKS:                 # /bin -> usr/bin and the like, as on the machine
        path = "/" + name
        if os.path.islink(path):
            box += ["--symlink", os.readlink(path), path]
        elif os.path.isdir(path):
            box += ["--ro-bind", path, path]
    box += ["--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", SCRATCH]
    editor = nvim()
    if editor and not _under(editor, "/usr"):
        root = str(pathlib.Path(editor).parents[1])     # <root>/bin/nvim, <root>/share/nvim
        box += ["--ro-bind", root, root]
    box += ["--ro-bind", str(HERE), str(HERE), "--bind", work, work]
    for folder in rw:
        box += ["--bind", str(folder), str(folder)]
    # /dev is remounted too: its devices still work, but files can no longer be
    # made in it or in /dev/shm, which are held in memory.
    box += ["--chdir", work, "--remount-ro", "/dev", "--remount-ro", "/",
            "--new-session", "--die-with-parent", "--cap-drop", "ALL", "--clearenv"]
    settings = dict(ENV, HOME=work, **{"XDG_%s_HOME" % kind: work + "/xdg"
                                       for kind in ("CONFIG", "DATA", "STATE", "CACHE")})
    if terminal and os.environ.get("TERM"):
        settings["TERM"] = os.environ["TERM"]
    settings.update(env or {})
    for name, value in settings.items():
        box += ["--setenv", name, value]
    # The process limit is set inside: there it counts the box's own processes.
    # Set outside, it would count every process the caller has on the machine.
    inside = ["prlimit", "--nproc=%d" % PROCESSES] + list(argv)
    return limits + box + ["--"] + inside


@functools.lru_cache(maxsize=None)
def unavailable():
    """Why the box cannot be used on this machine, or None when it can.

    Tried, not assumed: bubblewrap being installed does not mean it may create
    the namespaces, so one box is started and asked to run Neovim."""
    editor = nvim()
    if editor is None:
        return "Neovim is not installed"
    for tool, package in (("bwrap", "bubblewrap"), ("prlimit", "util-linux")):
        if shutil.which(tool) is None:
            return "%s is not installed" % package
    if not os.path.exists(PYTHON):
        return "%s is missing" % PYTHON
    import tempfile
    with tempfile.TemporaryDirectory(prefix="vimbot-box-") as work:
        try:
            run = subprocess.run(command([editor, "--version"], work), stdin=subprocess.DEVNULL,
                                 capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return "the box could not be started: %s" % exc
    if run.returncode != 0 or not run.stdout.startswith("NVIM"):
        return "the box could not be started: %s" % (run.stderr.strip() or "exit %d" % run.returncode)
    return None
