#!/usr/bin/env python3
"""Try the plugin by hand, with Neovim in the box.

    python3 scripts/nvim/try_in_box.py [file] [--endpoint URL] [--max-lines N]

Opens a COPY of `file`, or a few sample lines, in a Neovim that runs in the box of
box.py, with the plugin loaded: `:VimBot <instruction>` works as it does anywhere.
Whatever a command does when you press Enter, it does to the copy. The box has no
network, no home folder and nothing of this repository but the plugin, and it
cannot write outside its work folder. The file you named is never touched.

The tool server runs outside the box with this interpreter, as it does in use, so
it needs its packages and the model's endpoint (scripts/serve). bridge.py joins the
two. The server's log is `server.log` in the work folder, which Neovim can open.

When Neovim exits, the work folder is kept and its path printed.
"""
import argparse
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import box                          # noqa: E402
from bridge import Bridge           # noqa: E402

SAMPLE = "milk\n\neggs\n\nbread\n"

INIT = """\
vim.opt.rtp:prepend([==[{plugin}]==])
require("vimbot").setup({{
  server_cmd = {{ [==[{python}]==], [==[{bridge}]==], [==[{socket}]==] }},
  max_lines = {max_lines},
  autostart = true,
}})
"""


def prepare(source, work):
    """The copy that will be edited, in the work folder."""
    copy = pathlib.Path(work) / (pathlib.Path(source).name if source else "sample.txt")
    if source:
        shutil.copyfile(source, copy)
    else:
        copy.write_text(SAMPLE, encoding="utf-8")
    return copy


def editor_command(work, copy, socket_path, socket_folder, max_lines):
    """Neovim in the box, on the copy, with the plugin pointed at the bridge."""
    init = pathlib.Path(work) / "init.lua"
    init.write_text(INIT.format(plugin=HERE, python=box.PYTHON, bridge=HERE / "bridge.py",
                                socket=socket_path, max_lines=max_lines), encoding="utf-8")
    argv = [box.nvim(), "-n", "-i", "NONE", "-u", str(init), str(copy)]
    # A session by hand lasts longer than a test, so it gets more processor time.
    return box.command(argv, work, rw=[socket_folder], terminal=True, cpu_seconds=600)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("file", nargs="?", help="the file to open a copy of (default: a few sample lines)")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8011", help="where the model is served")
    ap.add_argument("--max-lines", type=int, default=19, help="the longest buffer the plugin sends")
    args = ap.parse_args(argv)
    reason = box.unavailable()
    if reason:
        print("the box cannot be used here: %s" % reason, file=sys.stderr)
        return 2
    if args.file and not pathlib.Path(args.file).is_file():
        print("no such file: %s" % args.file, file=sys.stderr)
        return 2
    work = tempfile.mkdtemp(prefix="vimbot-try-")
    copy = prepare(args.file, work)

    def stop(signum, frame):            # a closed terminal still stops the server and clears the socket
        raise SystemExit(128 + signum)
    for signum in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(signum, stop)
    server = [sys.executable, str(REPO / "scripts" / "serve" / "mcp_server.py"), "--endpoint", args.endpoint]
    with Bridge(server, log=str(pathlib.Path(work) / "server.log")) as link:
        status = subprocess.call(editor_command(work, copy, link.path, link.folder, args.max_lines))
    print("the edited copy: %s" % copy)
    if args.file:
        print("the original was not touched: %s" % args.file)
    return status


if __name__ == "__main__":
    sys.exit(main())
