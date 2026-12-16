-- :checkhealth vimbot
local M = {}

-- Is anything listening where the model is served? A plain connection attempt:
-- no request is sent.
local function listening(endpoint)
  local host, port = endpoint:match("^%a+://([^:/]+):?(%d*)")
  if not host then
    return nil, "cannot read a host from " .. endpoint
  end
  port = tonumber(port) or 80
  local addresses = vim.uv.getaddrinfo(host, nil, { socktype = "stream" })
  if not addresses or not addresses[1] then
    return nil, "cannot resolve " .. host
  end
  local tcp, done, ok = vim.uv.new_tcp(), false, false
  tcp:connect(addresses[1].addr, port, function(err)
    ok, done = err == nil, true
  end)
  vim.wait(2000, function() return done end, 20)
  if not tcp:is_closing() then
    tcp:close()
  end
  return ok, ("%s:%d"):format(host, port)
end

function M.check()
  local health = vim.health
  local vimbot = require("vimbot")
  health.start("vimbot")

  if vim.fn.has("nvim-0.10") == 1 then
    health.ok("this Neovim is 0.10 or later")
  else
    health.error("this Neovim is older than 0.10", { "Use Neovim 0.10 or later." })
  end

  local cmd = vimbot.server_cmd()
  if vim.fn.executable(cmd[1]) == 1 then
    health.ok(("the tool server's interpreter is executable: %s"):format(cmd[1]))
  else
    health.error(("the tool server's interpreter is not executable: %s"):format(cmd[1]),
      { "Set `python` in require('vimbot').setup{} to the interpreter that has the server's packages." })
  end
  if not vimbot.config.server_cmd then
    if vim.uv.fs_stat(vimbot.config.server) then
      health.ok("the tool server's script is there: " .. vimbot.config.server)
    else
      health.error("the tool server's script is missing: " .. vimbot.config.server,
        { "Set `server` in require('vimbot').setup{} to scripts/serve/mcp_server.py." })
    end
  end

  local ok, where = listening(vimbot.config.endpoint)
  if ok then
    health.ok("something is listening where the model is served: " .. where)
  elseif ok == false then
    health.warn("nothing is listening where the model is served: " .. where,
      { "Start the model's endpoint (scripts/serve/serve.sh), or set `endpoint`." })
  else
    health.warn(where)
  end

  local status = require("vimbot.client").status()
  if status.ready then
    health.ok("the tool server is running")
  elseif status.running then
    health.info("the tool server is starting")
  else
    health.info("the tool server is not running: the first :VimBot starts it")
  end
  health.info(("texts of up to %d lines are sent (max_lines)"):format(vimbot.config.max_lines))
end

return M
