#!/usr/bin/env python3
"""Carries the tool server's standard input and output through the box's wall.

When Neovim runs in the box (box.py) it has no network and sees nothing of the
repository but the plugin. The real tool server cannot run in there: it needs its
packages, the model's endpoint and a sandbox of its own. So it runs outside, as it
always does, and the two are joined by a Unix socket in a folder both can reach:

    inside    python3 bridge.py <socket>     the plugin's server command: its standard
                                             input and output are relayed to the socket
    outside   Bridge(command)                accepts that connection, starts `command`
                                             for it and relays its input and output

Only bytes cross: the JSON lines of the protocol. Standard library only.
"""
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading

CHUNK = 65536


def _write_all(fd, data):
    while data:
        data = data[os.write(fd, data):]


def relay(path):
    """Inside the box: standard input to the socket, the socket to standard output."""
    link = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        link.connect(path)
    except OSError as exc:
        print("no tool server is listening at %s: %s" % (path, exc), file=sys.stderr)
        return 1

    def up():
        try:
            while True:
                data = os.read(0, CHUNK)
                if not data:
                    break
                link.sendall(data)
            link.shutdown(socket.SHUT_WR)
        except OSError:
            pass

    threading.Thread(target=up, daemon=True).start()
    try:
        while True:
            data = link.recv(CHUNK)
            if not data:
                break
            _write_all(1, data)
    except OSError:
        pass
    return 0


class Bridge:
    """Outside the box: a socket that gives each connection a tool server of its own.

    `folder` is the socket's folder, to be shared with the box for writing, and
    `path` the socket in it. The server's standard error goes to `log`."""

    def __init__(self, command, log=None):
        self.command, self.log = list(command), log
        base = tempfile.gettempdir()
        if len(base) > 40:              # a socket's path may be no longer than about 100 bytes
            base = "/tmp"
        self.folder = tempfile.mkdtemp(prefix="vimbot-", dir=base)
        self.path = os.path.join(self.folder, "server")
        self._servers, self._closed = [], False
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(self.path)
        self._listener.listen(4)
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                link, _ = self._listener.accept()
            except OSError:
                return                  # closed
            threading.Thread(target=self._serve, args=(link,), daemon=True).start()

    def _serve(self, link):
        log = open(self.log, "ab") if self.log else subprocess.DEVNULL
        try:
            server = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=log)
        finally:
            if self.log:
                log.close()
        self._servers.append(server)

        def down():                     # the server's answers, to the box
            try:
                while True:
                    data = os.read(server.stdout.fileno(), CHUNK)
                    if not data:
                        break
                    link.sendall(data)
            except OSError:
                pass
            try:
                link.shutdown(socket.SHUT_WR)
            except OSError:
                pass

        threading.Thread(target=down, daemon=True).start()
        try:                            # the box's requests, to the server
            while True:
                data = link.recv(CHUNK)
                if not data:
                    break
                server.stdin.write(data)
                server.stdin.flush()
        except OSError:
            pass
        try:
            server.stdin.close()        # the box is gone: the server stops at the end of its input
        except OSError:
            pass

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._listener.close()
        for server in self._servers:
            try:
                server.stdin.close()
            except OSError:
                pass
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        shutil.rmtree(self.folder, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__":
    sys.exit(relay(sys.argv[1]))
