-- Commands of the vimBot plugin. The code is in lua/vimbot/.
if vim.g.loaded_vimbot then
  return
end
vim.g.loaded_vimbot = true

if vim.fn.has("nvim-0.10") ~= 1 then
  vim.notify("vimBot needs Neovim 0.10 or later", vim.log.levels.WARN)
  return
end

vim.api.nvim_create_user_command("VimBot", function(opts)
  require("vimbot").ask(opts.args)
end, { nargs = "*", desc = "Ask vimBot for the Vim command that makes an edit" })

vim.api.nvim_create_user_command("VimBotLast", function()
  require("vimbot").last()
end, { desc = "Put vimBot's last answer on the command line again" })

vim.api.nvim_create_user_command("VimBotLog", function()
  require("vimbot").log()
end, { desc = "Show what vimBot's tool server wrote" })

vim.api.nvim_create_user_command("VimBotStop", function()
  require("vimbot").stop()
end, { desc = "Stop vimBot's tool server" })
