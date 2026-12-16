"""What the plugin's tests share: one way to drive Neovim, always inside the box.

`drive()` writes a short Lua driver, starts a windowless Neovim in the box (box.py)
with nothing but this plugin on its runtime path, and returns what the driver wrote
down and what the stand-in server (fake_server.py) received. Neovim is started
nowhere else in these tests, so no test can run a command on the machine itself.
"""
import json
import pathlib
import subprocess

import box

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]

# What every driver starts with. `P` holds the paths; `obs` is what the test reads back.
PREAMBLE = r"""
local P = vim.json.decode([==[%s]==])
local obs = { notes = {} }
vim.notify = function(msg) table.insert(obs.notes, msg) end

local function keys(text)
  vim.api.nvim_feedkeys(vim.api.nvim_replace_termcodes(text, true, false, true), "n", false)
end

-- Leave the command line the way a user's Esc does. A fed Esc would run the
-- line instead: only a typed one cancels, and Ctrl-C cancels either way.
local function leave_cmdline()
  keys("<C-c>")
end

local function finish()
  obs.buffer = vim.api.nvim_buf_get_lines(0, 0, -1, false)
  obs.mode = vim.api.nvim_get_mode().mode
  obs.cmdtype = vim.fn.getcmdtype()
  obs.cmdline = vim.fn.getcmdline()
  obs.floats = {}
  for _, win in ipairs(vim.api.nvim_list_wins()) do
    if vim.api.nvim_win_get_config(win).relative ~= "" then
      table.insert(obs.floats, vim.api.nvim_buf_get_lines(vim.api.nvim_win_get_buf(win), 0, -1, false))
    end
  end
  local f = assert(io.open(P.out, "w"))
  f:write(vim.json.encode(obs))
  f:close()
  os.exit(0)
end

-- Run `after` once `cond` holds. Giving up is written down, and ends the run.
local function once(cond, after)
  local timer, waited, done = vim.uv.new_timer(), 0, false
  timer:start(10, 10, vim.schedule_wrap(function()
    if done then return end
    waited = waited + 10
    local ok = cond()
    if ok or waited >= P.patience_ms then
      done = true
      timer:stop()
      timer:close()
      if ok then after() else obs.gave_up = true; finish() end
    end
  end))
end

local function on_cmdline()
  return vim.fn.getcmdtype() == ":" and vim.fn.getcmdline() ~= ""
end

local function noted(text)
  return function()
    for _, note in ipairs(obs.notes) do
      if note:find(text, 1, true) then return true end
    end
    return false
  end
end

local function vimbot(extra)
  local options = { server_cmd = { P.python, P.fake, P.script, P.log }, timeout_ms = 5000 }
  for k, v in pairs(extra or {}) do options[k] = v end
  require("vimbot").setup(options)
end

local function text(lines, cursor)
  vim.api.nvim_buf_set_lines(0, 0, -1, false, lines)
  vim.api.nvim_win_set_cursor(0, cursor or { 1, 0 })
end
"""


def drive(tmp_path, results, body, script=None, patience_ms=5000, timeout=60, rw=(), **more):
    """Run one driver in the box. Returns what it observed and what the server received.

    `tmp_path` is the box's one writable folder. `rw` shares more folders for
    writing, and `more` adds entries to the driver's `P`."""
    paths = {"out": tmp_path / "obs.json", "script": tmp_path / "script.json",
             "log": tmp_path / "log.jsonl", "driver": tmp_path / "driver.lua"}
    paths["script"].write_text(json.dumps(dict(script or {}, results=results)), encoding="utf-8")
    P = {"out": str(paths["out"]), "script": str(paths["script"]), "log": str(paths["log"]),
         "python": box.PYTHON, "fake": str(HERE / "fake_server.py"), "bridge": str(HERE / "bridge.py"),
         "plugin": str(HERE), "repo": str(REPO), "work": str(tmp_path), "patience_ms": patience_ms}
    P.update(more)
    paths["driver"].write_text(PREAMBLE % json.dumps(P) + body, encoding="utf-8")
    argv = [box.nvim(), "--clean", "--headless", "-n",
            "--cmd", "lua vim.opt.rtp:prepend([==[%s]==])" % HERE,
            "-c", "lua dofile([==[%s]==])" % paths["driver"]]
    run = subprocess.run(box.command(argv, tmp_path, rw=rw), stdin=subprocess.DEVNULL,
                         capture_output=True, text=True, timeout=timeout)
    assert paths["out"].exists(), "the driver wrote nothing:\n%s\n%s" % (run.stdout, run.stderr)
    obs = json.loads(paths["out"].read_text(encoding="utf-8"))
    log = []
    if paths["log"].exists():
        log = [json.loads(line) for line in paths["log"].read_text(encoding="utf-8").splitlines()]
    assert not obs.get("gave_up"), "the driver gave up waiting: %s" % obs
    return obs, log


def calls(log):
    return [m["params"] for m in log if m.get("method") == "tools/call"]
