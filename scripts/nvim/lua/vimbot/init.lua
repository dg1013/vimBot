-- vimBot in Neovim: ask for an edit in plain words, get a Vim command to run yourself.
--
--   :VimBot delete every blank line
--
-- The open buffer and the cursor go to the tool server (scripts/serve/mcp_server.py),
-- which returns a command, or one clarifying question when the model's own sampled
-- answers disagree. The command is put on the command line and left for the user:
-- this plugin never runs it.
local client = require("vimbot.client")
local show = require("vimbot.show")

local M = {}

local defaults = {
  -- The interpreter that has the tool server's packages.
  python = "python3",
  -- The tool server's script. By default the one in this repository.
  server = vim.fs.normalize(vim.fs.joinpath(
    vim.fs.dirname(debug.getinfo(1, "S").source:sub(2)), "..", "..", "..", "serve", "mcp_server.py")),
  -- Where the model is served.
  endpoint = "http://127.0.0.1:8011",
  -- The whole command that starts the tool server, as a list, in place of the three above.
  server_cmd = false,
  -- The longest text that is sent. The model was trained on texts of up to 19
  -- lines, and how it does on longer ones has not been measured.
  max_lines = 19,
  -- How long one answer may take, the server's start included.
  timeout_ms = 60000,
  -- Start the tool server when setup() is called, not on the first request. It
  -- takes several seconds to load, which the first request otherwise waits for.
  autostart = false,
}

M.config = vim.deepcopy(defaults)

function M.setup(options)
  for key, value in pairs(options or {}) do
    if defaults[key] == nil then
      error(("vimbot: unknown option %q"):format(key))
    end
    if type(value) ~= type(defaults[key]) and not (key == "server_cmd" and type(value) == "table") then
      error(("vimbot: option %q must be a %s"):format(key, key == "server_cmd" and "list" or type(defaults[key])))
    end
    M.config[key] = value
  end
  if M.config.autostart then
    M.start()
  end
end

function M.server_cmd()
  local c = M.config
  return c.server_cmd or { c.python, c.server, "--endpoint", c.endpoint }
end

-- Is `s` well-formed UTF-8? The tool server reads its input as UTF-8 and stops on
-- anything else, taking an open question with it, so such text is never sent.
local function is_utf8(s)
  if not s:find("[\128-\255]") then
    return true
  end
  local i, n = 1, #s
  while i <= n do
    local b = s:byte(i)
    local extra, low, high = 0, 0x80, 0xBF
    if b < 0x80 then
      extra = 0
    elseif b >= 0xC2 and b <= 0xDF then
      extra = 1
    elseif b == 0xE0 then
      extra, low = 2, 0xA0
    elseif (b >= 0xE1 and b <= 0xEC) or b == 0xEE or b == 0xEF then
      extra = 2
    elseif b == 0xED then
      extra, high = 2, 0x9F
    elseif b == 0xF0 then
      extra, low = 3, 0x90
    elseif b >= 0xF1 and b <= 0xF3 then
      extra = 3
    elseif b == 0xF4 then
      extra, high = 3, 0x8F
    else
      return false
    end
    for k = 1, extra do
      local c = s:byte(i + k)
      if not c or c < low or c > high then
        return false
      end
      low, high = 0x80, 0xBF
    end
    i = i + extra + 1
  end
  return true
end

-- The last answer, and what it was an answer to.
local last = nil
-- Counts requests. An answer to any but the newest is dropped without a word.
local newest = 0

-- A request remembers the text and the cursor it was made for. An answer is good
-- only for those: after an edit or a move it could do something else entirely.
local function snapshot()
  local buf = vim.api.nvim_get_current_buf()
  local cursor = vim.api.nvim_win_get_cursor(0)
  -- While Neovim is starting, the cursor of a window nothing has touched reads as
  -- line 0. It is on line 1, and reads so a moment later.
  cursor[1] = math.max(cursor[1], 1)
  return {
    buf = buf,
    win = vim.api.nvim_get_current_win(),
    tick = vim.api.nvim_buf_get_changedtick(buf),
    cursor = cursor,
  }
end

local function stale(at)
  if not vim.api.nvim_buf_is_valid(at.buf) or vim.api.nvim_get_current_buf() ~= at.buf
      or vim.api.nvim_get_current_win() ~= at.win then
    return "the buffer or window changed"
  end
  if vim.api.nvim_buf_get_changedtick(at.buf) ~= at.tick then
    return "the text changed"
  end
  local cursor = vim.api.nvim_win_get_cursor(0)
  if cursor[1] ~= at.cursor[1] or cursor[2] ~= at.cursor[2] then
    return "the cursor moved"
  end
end

local function present(answer)
  local why = stale(answer.at)
  if why then
    show.warn(why .. ", so the answer was dropped. Ask again.")
    return
  end
  local mode = vim.api.nvim_get_mode()
  if mode.mode ~= "n" or mode.blocking then
    show.info("the answer is ready. In Normal mode, :VimBotLast shows it.")
    return
  end
  show.command(answer.result)
end

local on_result

local function ask_question(at, result)
  vim.ui.input({ prompt = "vimBot asks: " .. result.question .. " " }, function(reply)
    if reply == nil or vim.trim(reply) == "" or not is_utf8(reply) then
      show.info("no reply, so there is no command. Ask again to start over.")
      return
    end
    show.status("thinking...")
    client.call(M.server_cmd(), "vimBot_reply", { dialogue_id = result.dialogue_id, reply = reply },
      function(err, answer) on_result(at, err, answer, true) end, M.config.timeout_ms)
  end)
end

on_result = function(at, err, result, replied)
  if at.request ~= newest then
    return -- a newer request has been made since
  end
  if err then
    if #client.status().log > 0 then
      err = err .. " (:VimBotLog shows the server's log)"
    end
    show.error(err)
    return
  end
  if result.type == "command" then
    local why = show.unusable(result.paste)
    if why then
      show.error(why)
      return
    end
    last = { at = at, result = { mode = result.mode, command = result.command or "", paste = result.paste } }
    present(last)
  elseif result.type == "question" then
    if replied or type(result.question) ~= "string" or type(result.dialogue_id) ~= "string" then
      show.error("the tool server sent a question this plugin cannot put to you")
      return
    end
    local why = stale(at)
    if why then
      show.warn(why .. ", so the question was dropped. Ask again.")
      return
    end
    ask_question(at, result)
  elseif result.type == "refused" then
    show.warn("no command: " .. tostring(result.reason or "the answer was outside the editing scope"))
  elseif result.type == "error" then
    show.error(tostring(result.message or "the tool server gave no reason"))
  else
    show.error("the tool server sent an answer of an unknown kind")
  end
end

--- Ask for the command that carries out `instruction` on the current buffer.
function M.ask(instruction)
  instruction = vim.trim(instruction or "")
  if instruction == "" then
    vim.ui.input({ prompt = "vimBot: " }, function(typed)
      if typed and vim.trim(typed) ~= "" then
        M.ask(typed)
      end
    end)
    return
  end
  local at = snapshot()
  local lines = vim.api.nvim_buf_get_lines(at.buf, 0, -1, false)
  if #lines > M.config.max_lines then
    show.warn(("this buffer has %d lines and at most %d are sent (max_lines)")
      :format(#lines, M.config.max_lines))
    return
  end
  for _, line in ipairs(lines) do
    if line:find("[%z\n]") then
      show.warn("this buffer holds a NUL character, so it cannot be sent as text")
      return
    end
  end
  local text = table.concat(lines, "\n") .. "\n"
  if not is_utf8(text) then
    show.warn("this buffer is not valid UTF-8 text, so it cannot be sent")
    return
  end
  if not is_utf8(instruction) then
    show.warn("the instruction is not valid UTF-8 text, so it cannot be sent")
    return
  end
  last = nil
  newest = newest + 1
  at.request = newest
  show.status(client.status().ready and "thinking..." or "starting the tool server, then thinking...")
  client.call(M.server_cmd(), "vimBot_translate", {
    instruction = instruction,
    buffer = text,
    cursor_line = at.cursor[1],
    cursor_col = at.cursor[2] + 1, -- the server counts columns in bytes from 1, the API from 0
  }, function(err, result) on_result(at, err, result, false) end, M.config.timeout_ms)
end

--- Put the last answer on the command line again.
function M.last()
  if not last then
    show.info("there is no answer to show")
    return
  end
  present(last)
end

--- Show what the tool server wrote on its standard error.
function M.log()
  show.log(client.status().log)
end

--- Start the tool server now, so the first request does not wait for it.
function M.start()
  local err = client.start(M.server_cmd(), M.config.timeout_ms)
  if err then
    show.error(err)
  end
end

--- Stop the tool server. The next request starts it again.
function M.stop()
  client.stop()
end

return M
