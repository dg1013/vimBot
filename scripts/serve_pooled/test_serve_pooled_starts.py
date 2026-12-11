"""Tests for starting and stopping the endpoints (scripts/serve/pidfile.sh's ep_free and ep_up,
as serve_pooled.sh and the other launchers use them): stand-ins for conda and nvidia-smi, no GPU.
`pytest scripts/serve_pooled`."""
import pathlib

HERE = pathlib.Path(__file__).resolve().parent


FAKE_CONDA = r'''#!/usr/bin/env bash
# Stands in for `conda run ... vllm serve ... --port N --served-model-name A --lora-modules B=path`:
# an HTTP listener on N whose /v1/models names A and B, or an exit if N is taken.
# FAKE_EXIT=1 exits at once, as a launch that dies on its way up.
[ "${FAKE_EXIT:-0}" = 1 ] && exit 1
port="" names=()
while [ $# -gt 0 ]; do
  case "$1" in
    --port) port=$2; shift ;;
    --served-model-name) names+=("$2"); shift ;;
    --lora-modules) names+=("${2%%=*}"); shift ;;
  esac
  shift
done
exec "%s" -c '
import http.server, json, sys
body = json.dumps({"data": [{"id": n} for n in sys.argv[2:]]}).encode()
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
try:
    srv = http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H)
except OSError as e:
    print("bind failed:", e, file=sys.stderr); sys.exit(1)
srv.serve_forever()
' "$port" "${names[@]}"
'''


def _free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _models(port):
    import json
    import urllib.request
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/v1/models" % port, timeout=3) as r:
            return [m["id"] for m in json.loads(r.read())["data"]]
    except OSError:
        return None


def _alive(pid):
    try:
        return pathlib.Path("/proc/%d/stat" % pid).read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def test_a_second_start_keeps_the_running_endpoints_and_their_records(tmp_path):
    """A second start replaced both pid records before it looked, then took the old
    endpoints' answers for its own launches, which had died on the taken ports: it said
    "both up", and the stop that followed could reach neither old endpoint."""
    import os
    import subprocess
    import sys
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "conda").write_text(FAKE_CONDA % sys.executable)
    (fake / "nvidia-smi").write_text("#!/bin/sh\necho '1 MiB'\n")
    for f in fake.iterdir():
        f.chmod(0o755)
    out, p4, p9 = tmp_path / "out", _free_port(), _free_port()
    env = dict(os.environ, PATH="%s:%s" % (fake, os.environ["PATH"]), OUT=str(out), P4=str(p4), P9=str(p9), EP_POLL="1")

    def script(*args, **more):
        return subprocess.run(["bash", str(HERE / "serve_pooled.sh"), *args], capture_output=True, text=True,
                              timeout=120, env=dict(env, **more))

    started, foreign = [], None
    try:
        first = script("start")
        records = {m: (out / ("vllm_%s.pid" % m)).read_text() for m in ("4b", "9b")}
        started = [int(r) for r in records.values()]
        assert first.returncode == 0 and "both up" in first.stdout, first.stdout + first.stderr
        assert _models(p4) == ["qwen3.5-4b-served", "verifier"] and _models(p9) == ["qwen3.5-9b-base", "served9b"]

        again = script("start")
        assert again.returncode == 1 and "still running" in again.stdout and "up" not in again.stdout
        assert {m: (out / ("vllm_%s.pid" % m)).read_text() for m in ("4b", "9b")} == records
        assert all(_alive(pid) for pid in started)

        stop = script("stop")
        assert stop.returncode == 0 and _models(p4) is None and _models(p9) is None
        assert not any(_alive(pid) for pid in started) and not list(out.glob("*.pid"))

        foreign = subprocess.Popen([sys.executable, "-m", "http.server", str(p9), "--bind", "127.0.0.1"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(50):
            if subprocess.run(["bash", "-c", ". %s; ep_listening %d" % (HERE.parent / "serve" / "pidfile.sh", p9)]).returncode == 0:
                break
            import time
            time.sleep(0.1)
        taken = script("start")
        assert taken.returncode == 1 and "port %d is in use" % p9 in taken.stdout
        assert not list(out.glob("*.pid")) and _models(p4) is None and foreign.poll() is None

        foreign.terminate()
        foreign.wait(10)
        dies = script("start", FAKE_EXIT="1")
        assert dies.returncode == 1 and "exited before it served" in dies.stdout and "up:" not in dies.stdout
    finally:
        for pid in started:
            if _alive(pid):
                os.kill(pid, 15)
        if foreign is not None and foreign.poll() is None:
            foreign.kill()
        script("stop")


def test_a_listener_counts_as_the_start_only_when_it_carries_the_starts_mark(tmp_path):
    import os
    import subprocess
    import sys
    helper = HERE.parent / "serve" / "pidfile.sh"
    port = _free_port()
    other = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             env=dict(os.environ, VIMBOT_ENDPOINT="mark-of-another-start"))
    try:
        def owns(mark):
            return subprocess.run(["bash", "-c", ". %s; ep_owns %d %s" % (helper, port, mark)]).returncode
        for _ in range(50):
            if owns("mark-of-another-start") == 0:
                break
            import time
            time.sleep(0.1)
        assert owns("mark-of-another-start") == 0 and owns("mark-of-this-start") == 1
    finally:
        other.kill()


def test_every_endpoint_launcher_checks_before_it_starts_and_waits_for_its_own():
    for rel in ("scripts/serve_pooled/serve_pooled.sh", "scripts/serve27b/serve27b.sh", "scripts/retr27b/serve.sh",
                "scripts/sys4b/serve4b.sh"):
        src = (HERE.parents[1] / rel).read_text(encoding="utf-8")
        assert src.count("ep_free ") >= 1 and src.count("ep_up ") == src.count("pid_save $!"), rel
        assert src.index("ep_free ") < src.index("setsid conda run"), rel
        assert "until curl" not in src and "\nup() {" not in src, rel
