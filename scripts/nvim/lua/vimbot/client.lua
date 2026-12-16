-- The tool server's client.
--
-- One long-lived process per Neovim session, spoken to in JSON-RPC 2.0 with one
-- message per line on its standard input and output (the Model Context Protocol's
-- stdio transport). The process is kept because it takes seconds to start and
-- because it holds an open clarifying question between two calls.
--
-- Nothing here looks at what a result says: `call` hands the tool's own object to
-- its callback, on the main loop.
local M = {}

local PROTOCOL = "2025-06-18"
local LOG_LINES = 200

local state = {
  job = nil,      -- channel id of the running server
  cmd = nil,      -- the command it was started with
  ready = false,  -- the handshake is done
  next_id = 0,
  pending = {},   -- request id -> callback(err, result)
  waiting = {},   -- calls made before the handshake finished
  partial = "",   -- an unfinished line of output
  log = {},       -- the server's last lines on standard error
}

local function log(line)
  if line == "" then
    return
  end
  table.insert(state.log, line)
  if #state.log > LOG_LINES then
    table.remove(state.log, 1)
  end
end

-- Fail every call that is still waiting for an answer.
local function fail_all(reason)
  local callbacks = {}
  for _, cb in pairs(state.pending) do
    table.insert(callbacks, cb)
  end
  for _, call in ipairs(state.waiting) do
    table.insert(callbacks, call.cb)
  end
  state.pending, state.waiting = {}, {}
  for _, cb in ipairs(callbacks) do
    cb(reason)
  end
end

-- What a tools/call answer holds: the tool's own object, or the reason there is none.
local function tool_result(result)
  if type(result) ~= "table" then
    return "the tool server sent an answer with no result"
  end
  local text = type(result.content) == "table" and result.content[1] and result.content[1].text
  if result.isError then
    return "the tool server reported a fault: " .. tostring(text or "no detail")
  end
  local object = result.structuredContent
  if type(object) ~= "table" then
    local ok, decoded = pcall(vim.json.decode, text or "")
    object = ok and decoded or nil
  end
  if type(object) ~= "table" then
    return "the tool server sent an answer this plugin cannot read"
  end
  return nil, object
end

local function send(message)
  local ok, line = pcall(vim.json.encode, message)
  if not ok then
    return "the request could not be written as JSON"
  end
  -- A write that fails means the server is going down. Its exit says why, and
  -- tells every waiting call, so a failed write is not reported here.
  pcall(vim.fn.chansend, state.job, line .. "\n")
end

local function request(method, params, cb, timeout_ms)
  state.next_id = state.next_id + 1
  local id = state.next_id
  local err = send({ jsonrpc = "2.0", id = id, method = method, params = params })
  if err then
    cb(err)
    return
  end
  state.pending[id] = cb
  vim.defer_fn(function()
    if state.pending[id] == cb then
      state.pending[id] = nil
      cb(("the tool server did not answer within %g seconds"):format(timeout_ms / 1000))
    end
  end, timeout_ms)
end

local function on_message(message)
  if type(message) ~= "table" or message.id == nil or message.method ~= nil then
    return -- a notification or a request from the server: nothing here needs either
  end
  local cb = state.pending[message.id]
  if not cb then
    return -- answered after its time ran out
  end
  state.pending[message.id] = nil
  if message.error then
    cb("the tool server refused the request: " .. tostring(message.error.message))
  else
    cb(nil, message.result)
  end
end

-- Job output arrives as a list of lines whose first item continues the last
-- unfinished line and whose last item is unfinished itself.
local function on_stdout(job, data)
  if job ~= state.job then
    return -- a server that was stopped and replaced
  end
  data[1] = state.partial .. data[1]
  for i = 1, #data - 1 do
    if data[i] ~= "" then
      local ok, message = pcall(vim.json.decode, data[i])
      if ok then
        on_message(message)
      else
        log("unreadable line from the tool server: " .. data[i]:sub(1, 200))
      end
    end
  end
  state.partial = data[#data]
end

local function on_stderr(job, data)
  if job ~= state.job then
    return
  end
  for _, line in ipairs(data) do
    log(line)
  end
end

local function on_exit(job, code)
  if job ~= state.job then
    return
  end
  state.job, state.ready, state.partial = nil, false, ""
  local reason = ("the tool server stopped (exit code %d)"):format(code)
  if state.log[#state.log] then
    reason = reason .. ": " .. state.log[#state.log]
  end
  fail_all(reason)
end

local function launch(cmd, timeout_ms)
  if vim.fn.executable(cmd[1]) ~= 1 then
    return ("cannot start the tool server: %s is not an executable"):format(cmd[1])
  end
  state.log, state.partial, state.ready = {}, "", false
  local ok, job = pcall(vim.fn.jobstart, cmd, {
    on_stdout = on_stdout,
    on_stderr = on_stderr,
    on_exit = on_exit,
  })
  if not ok or job <= 0 then
    return "cannot start the tool server: " .. table.concat(cmd, " ")
  end
  state.job, state.cmd = job, cmd
  request("initialize", {
    protocolVersion = PROTOCOL,
    capabilities = vim.empty_dict(),
    clientInfo = { name = "vimbot.nvim", version = "0.1" },
  }, function(err)
    if job ~= state.job then
      return -- it stopped, and whoever stopped it has told the callers
    end
    if err then
      M.stop(err)
      return
    end
    send({ jsonrpc = "2.0", method = "notifications/initialized" })
    state.ready = true
    local waiting = state.waiting
    state.waiting = {}
    for _, call in ipairs(waiting) do
      M.call(cmd, call.tool, call.arguments, call.cb, call.timeout_ms)
    end
  end, timeout_ms)
end

--- Start the server if it is not running with this command already. Returns the
--- reason when it cannot be started.
function M.start(cmd, timeout_ms)
  if state.job and not vim.deep_equal(state.cmd, cmd) then
    M.stop("the tool server was restarted with new settings")
  end
  if state.job then
    return nil
  end
  local err = launch(cmd, timeout_ms)
  if not err and not state.job then
    err = "the tool server stopped while it was starting"
  end
  return err
end

--- Call one of the server's tools. `cb(err, object)` gets the tool's own object,
--- or the reason there is none. The server is started on the first call.
function M.call(cmd, tool, arguments, cb, timeout_ms)
  local err = M.start(cmd, timeout_ms)
  if err then
    cb(err)
    return
  end
  if not state.ready then
    table.insert(state.waiting, { tool = tool, arguments = arguments, cb = cb, timeout_ms = timeout_ms })
    return
  end
  request("tools/call", { name = tool, arguments = arguments }, function(err, result)
    if err then
      cb(err)
    else
      cb(tool_result(result))
    end
  end, timeout_ms)
end

--- Stop the server. Calls still waiting for an answer are told `reason`.
function M.stop(reason)
  local job = state.job
  if not job then
    return
  end
  state.job, state.ready, state.partial = nil, false, ""
  pcall(vim.fn.jobstop, job)
  fail_all(reason or "the tool server was stopped")
end

--- { running, ready, log }: for the health check and the log view.
function M.status()
  return { running = state.job ~= nil, ready = state.ready, log = vim.deepcopy(state.log) }
end

return M
