-- What the user sees.
--
-- A command is put on the command line and left there: Enter runs it, Esc drops
-- it, and that choice is the user's. Nothing in this plugin runs a command.
--
-- The text is placed with setcmdline(), never typed. Typed, a carriage return
-- inside an answer would act as Enter and run everything before it, and a tab
-- would start completion; set as text, both stay characters the user can read.
local M = {}

local function note_window(lines)
  local buf = vim.api.nvim_create_buf(false, true)
  vim.bo[buf].bufhidden = "wipe"
  vim.api.nvim_buf_set_lines(buf, 0, -1, false, lines)
  local width = 1
  for _, line in ipairs(lines) do
    width = math.max(width, vim.fn.strdisplaywidth(line))
  end
  local win = vim.api.nvim_open_win(buf, false, {
    relative = "editor",
    anchor = "SW",
    row = vim.o.lines - vim.o.cmdheight - 1,
    col = 0,
    width = math.min(width, vim.o.columns),
    height = math.min(#lines, math.max(1, vim.o.lines - vim.o.cmdheight - 2)),
    style = "minimal",
    focusable = false,
    noautocmd = true,
    zindex = 60,
  })
  return win
end

--- Lines worth showing beside a command: the keys behind a rendered answer, and
--- any setting of the user's that makes the command do something else here than
--- it did where the model's answers were checked (Vim with no configuration).
function M.notes(result)
  local lines = {}
  if result.mode == "keys" then
    table.insert(lines, "keys: " .. (result.command:gsub("[%z\n]", "?")))
  end
  if result.paste:find("%c") then
    table.insert(lines, "note: the command holds control characters, shown as ^M, ^I and the like")
  end
  if vim.o.gdefault then
    table.insert(lines, "note: 'gdefault' is on, so a g flag on :s means the opposite of what was assumed")
  end
  if vim.o.ignorecase and result.paste:find("/", 1, true) then
    table.insert(lines, "note: 'ignorecase' is on, so a pattern also matches other capitalization")
  end
  if not vim.o.magic then
    table.insert(lines, "note: 'magic' is off, so patterns are read differently than was assumed")
  end
  return lines
end

--- Why a command's paste form cannot go on the command line, or nil.
function M.unusable(paste)
  if type(paste) ~= "string" or paste:sub(1, 1) ~= ":" or #paste < 2 then
    return "the answer has no line to put on the command line"
  end
  -- A line feed or a NUL separates commands on the command line, as a bar does.
  -- The answer format allows neither, so one here means something went wrong.
  if paste:find("[%z\n]") then
    return "the answer holds a line break, which the answer format does not allow"
  end
end

--- Put `result.paste` on the command line, with its notes in a small window above
--- it until the command line is left. The caller has checked `unusable` and that
--- the editor is in Normal mode.
function M.command(result)
  local text = result.paste:sub(2)
  local notes = M.notes(result)
  local win = #notes > 0 and note_window(notes) or nil
  local placed = false
  local enter
  enter = vim.api.nvim_create_autocmd("CmdlineEnter", {
    pattern = ":",
    once = true,
    callback = function()
      placed = true
      vim.fn.setcmdline(text)
      if win then
        vim.cmd.redraw()
      end
    end,
  })
  if win then
    vim.api.nvim_create_autocmd("CmdlineLeave", {
      once = true,
      callback = vim.schedule_wrap(function()
        pcall(vim.api.nvim_win_close, win, true)
      end),
    })
  end
  -- The one key this plugin ever sends: the colon that opens the command line.
  vim.api.nvim_feedkeys(":", "n", false)
  -- If the command line never opened, do not leave the hook for a later one.
  vim.defer_fn(function()
    if not placed then
      pcall(vim.api.nvim_del_autocmd, enter)
      if win then
        pcall(vim.api.nvim_win_close, win, true)
      end
    end
  end, 1000)
end

function M.info(text)
  vim.notify("vimBot: " .. text, vim.log.levels.INFO)
end

function M.warn(text)
  vim.notify("vimBot: " .. text, vim.log.levels.WARN)
end

function M.error(text)
  vim.notify("vimBot: " .. text, vim.log.levels.ERROR)
end

--- A passing line that is not kept in the message history.
function M.status(text)
  vim.api.nvim_echo({ { "vimBot: " .. text } }, false, {})
end

--- The tool server's log, in a scratch window.
function M.log(lines)
  local buf = vim.api.nvim_create_buf(false, true)
  vim.bo[buf].bufhidden = "wipe"
  vim.api.nvim_buf_set_lines(buf, 0, -1, false, #lines > 0 and lines or { "(the tool server has written nothing)" })
  vim.bo[buf].modifiable = false
  vim.api.nvim_open_win(buf, true, { split = "below", height = math.min(15, math.max(3, #lines)) })
end

return M
