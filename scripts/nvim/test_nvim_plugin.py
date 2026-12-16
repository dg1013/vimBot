"""Tests for the Neovim plugin (scripts/nvim).

Run:  python3 -m pytest scripts/nvim          (not collected by `pytest tests/`)

No GPU, no model and, but for the last test, no packages. Each test starts a
windowless Neovim with nothing but this plugin on its runtime path, points it at
fake_server.py (the tool server's wire format with scripted answers) and drives it with
a few lines of Lua. The Lua writes down what a user would be looking at (the command
line, the mode, the buffer, the notes) and the server logs what reached it:
- a command is put on the command line and is not run, whatever it says;
- the text, the cursor and the user's words reach the server unchanged;
- the question goes to the user and the reply goes back;
- an answer for a text or a cursor that has since changed is dropped;
- control characters in an answer are set as text, never typed;
- every way the server can fail ends in a message, not in silence;
- the plugin's own code holds nothing that could run an answer.

Neovim runs in a box for every one of them (box.py; test_box.py shows that it holds),
so a test that did run a command could reach nothing but its own temporary folder.
The last test swaps the stand-in for the real tool server, round trip and sandbox with
a scripted model: they run outside the box, joined to it by bridge.py. Skipped when
the box cannot be used: no Neovim, or no bubblewrap.
"""
import json
import pathlib
import re
import shutil
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import box                                              # noqa: E402
import bridge                                           # noqa: E402
from harness import calls, drive                        # noqa: E402

pytestmark = pytest.mark.skipif(box.unavailable() is not None, reason=str(box.unavailable()))

EX = {"type": "command", "mode": "ex", "command": "g/^$/d", "paste": ":g/^$/d"}
KEYS = {"type": "command", "mode": "keys", "command": 'ci"done<Esc>',
        "paste": ':exe "normal! ci\\"done\\<Esc>"'}
GROCERIES = '{ "milk", "", "eggs", "", "bread" }'


def test_an_ex_answer_is_put_on_the_command_line_and_not_run(tmp_path):
    obs, log = drive(tmp_path, [EX], """
vimbot()
text(%s, { 3, 2 })
vim.cmd("VimBot delete every blank line")
once(on_cmdline, finish)
""" % GROCERIES)
    assert (obs["cmdtype"], obs["cmdline"], obs["mode"]) == (":", "g/^$/d", "c")
    assert obs["buffer"] == ["milk", "", "eggs", "", "bread"]         # nothing ran
    assert obs["floats"] == [] and obs["notes"] == []
    assert calls(log) == [{"name": "vimBot_translate", "arguments": {
        "instruction": "delete every blank line", "buffer": "milk\n\neggs\n\nbread\n",
        "cursor_line": 3, "cursor_col": 3}}]


def test_a_keys_answer_shows_its_rendered_line_and_the_keys(tmp_path):
    obs, _ = drive(tmp_path, [KEYS], """
vimbot()
text({ 'state("open")' }, { 1, 7 })
vim.cmd("VimBot change the text inside the quotes to done")
once(on_cmdline, finish)
""")
    assert obs["cmdline"] == 'exe "normal! ci\\"done\\<Esc>"' and obs["mode"] == "c"
    assert obs["floats"] == [['keys: ci"done<Esc>']]
    assert obs["buffer"] == ['state("open")']


def test_a_destructive_answer_is_only_ever_text(tmp_path):
    obs, _ = drive(tmp_path, [dict(EX, command="%d", paste=":%d")], """
vimbot()
text(%s)
vim.cmd("VimBot delete everything")
once(on_cmdline, finish)
""" % GROCERIES)
    assert obs["cmdline"] == "%d" and obs["buffer"] == ["milk", "", "eggs", "", "bread"]


def test_the_cursor_is_sent_in_bytes_and_the_words_unchanged(tmp_path):
    obs, log = drive(tmp_path, [EX, EX], r"""
vimbot()
text({ "naïve café", "second" }, { 1, 4 })                 -- on the v: ï is two bytes
vim.cmd([[VimBot swap "a" | b, keep 100% of # \n and <Esc>]])
once(on_cmdline, function()
  leave_cmdline()
  once(function() return vim.fn.getcmdtype() == "" end, function()
    require("vimbot").ask("  trim me  ")
    once(on_cmdline, finish)
  end)
end)
""")
    first, second = calls(log)
    assert first["arguments"] == {
        "instruction": 'swap "a" | b, keep 100% of # \\n and <Esc>',
        "buffer": "naïve café\nsecond\n", "cursor_line": 1, "cursor_col": 5}
    assert second["arguments"]["instruction"] == "trim me"
    assert [m["method"] for m in log].count("initialize") == 1     # one server for both
    assert obs["cmdline"] == "g/^$/d" and obs["buffer"] == ["naïve café", "second"]


def test_a_request_made_while_neovim_starts_has_its_cursor_on_line_one(tmp_path):
    """Until its window is first drawn, Neovim reports the cursor on line 0."""
    obs, log = drive(tmp_path, [EX], """
vimbot()
vim.api.nvim_buf_set_lines(0, 0, -1, false, %s)      -- and no cursor is set
obs.cursor_then = vim.api.nvim_win_get_cursor(0)
vim.cmd("VimBot delete every blank line")
once(on_cmdline, finish)
""" % GROCERIES)
    assert obs["cursor_then"] == [0, 0]
    assert calls(log)[0]["arguments"]["cursor_line"] == 1 and obs["cmdline"] == "g/^$/d"


def test_a_question_goes_to_the_user_and_the_reply_goes_back(tmp_path):
    question = {"type": "question", "dialogue_id": "d1",
                "question": "Should both lines that say plum change, or only one of them?"}
    answer = dict(EX, command="2s/plum/quince/", paste=":2s/plum/quince/")
    obs, log = drive(tmp_path, [question, answer], """
vimbot()
text({ "fruit: plum", "jam: plum", "pages: 12" })
vim.ui.input = function(options, on_reply)
  obs.prompt = options.prompt
  on_reply("only the jam line")
end
vim.cmd("VimBot change plum to quince")
once(on_cmdline, finish)
""")
    assert obs["prompt"] == "vimBot asks: Should both lines that say plum change, or only one of them? "
    assert calls(log)[1] == {"name": "vimBot_reply", "arguments": {
        "dialogue_id": "d1", "reply": "only the jam line"}}
    assert obs["cmdline"] == "2s/plum/quince/"
    assert obs["buffer"] == ["fruit: plum", "jam: plum", "pages: 12"]


def test_a_question_left_unanswered_sends_nothing_more(tmp_path):
    question = {"type": "question", "dialogue_id": "d1", "question": "Which one?"}
    obs, log = drive(tmp_path, [question, EX], """
vimbot()
text({ "a", "b" })
vim.ui.input = function(_, on_reply) on_reply(nil) end
vim.cmd("VimBot change it")
once(noted("no reply"), finish)
""")
    assert len(calls(log)) == 1 and obs["cmdtype"] == ""


@pytest.mark.parametrize("result, said", [
    ({"type": "refused", "reason": "the model's answer is outside the editing scope: shell escape (:!)"},
     "vimBot: no command: the model's answer is outside the editing scope: shell escape (:!)"),
    ({"type": "error", "message": "the model endpoint at http://127.0.0.1:8011/v1/completions did not answer"},
     "vimBot: the model endpoint at http://127.0.0.1:8011/v1/completions did not answer"),
    ({"type": "error", "message": "the text is too long for the model: the request is 2310 tokens and 1856 fit"},
     "vimBot: the text is too long for the model: the request is 2310 tokens and 1856 fit"),
    ({"type": "command", "mode": "ex", "command": "g/^$/d"},
     "vimBot: the answer has no line to put on the command line"),
    ({"type": "command", "mode": "ex", "command": "s/a/b/", "paste": ":s/a/b/\nqa!"},
     "vimBot: the answer holds a line break, which the answer format does not allow"),
    ({"type": "surprise"}, "vimBot: the tool server sent an answer of an unknown kind"),
    ({"type": "question", "question": "Which?"},
     "vimBot: the tool server sent a question this plugin cannot put to you"),
])
def test_what_is_not_a_command_is_said_and_nothing_is_put_on_the_command_line(tmp_path, result, said):
    obs, _ = drive(tmp_path, [result], """
vimbot()
text(%s)
vim.cmd("VimBot do something")
once(noted("vimBot:"), finish)
""" % GROCERIES)
    assert obs["notes"] == [said]
    assert (obs["cmdtype"], obs["mode"]) == ("", "n")
    assert obs["buffer"] == ["milk", "", "eggs", "", "bread"]


def test_a_text_longer_than_the_limit_is_not_sent(tmp_path):
    obs, log = drive(tmp_path, [EX], """
vimbot()
local lines = {}
for i = 1, 20 do lines[i] = "line " .. i end
text(lines)
vim.cmd("VimBot sort these")
once(noted("20 lines"), finish)
""")
    assert obs["notes"] == ["vimBot: this buffer has 20 lines and at most 19 are sent (max_lines)"]
    assert log == []                                                   # the server never started


@pytest.mark.parametrize("change, why", [
    ('vim.api.nvim_buf_set_lines(0, 0, 1, false, { "oat milk" })', "the text changed"),
    ("vim.api.nvim_win_set_cursor(0, { 5, 0 })", "the cursor moved"),
    ("vim.api.nvim_set_current_buf(vim.api.nvim_create_buf(true, false))",
     "the buffer or window changed"),
])
def test_an_answer_for_what_has_since_changed_is_dropped(tmp_path, change, why):
    obs, _ = drive(tmp_path, [dict(EX, __delay_s__=0.3)], """
vimbot()
text(%s)
vim.cmd("VimBot delete every blank line")
vim.defer_fn(function() %s end, 50)
once(noted("dropped"), finish)
""" % (GROCERIES, change))
    assert obs["notes"] == ["vimBot: %s, so the answer was dropped. Ask again." % why]
    assert obs["cmdtype"] == ""


def test_only_the_newest_request_is_answered(tmp_path):
    older = dict(EX, command="g/^$/d", paste=":g/^$/d", __delay_s__=0.3)
    newer = dict(EX, command="sort", paste=":sort")
    obs, log = drive(tmp_path, [older, newer], """
vimbot()
text(%s)
vim.cmd("VimBot delete every blank line")
vim.cmd("VimBot sort the lines")                     -- asked before the first answer is back
once(on_cmdline, function()
  vim.defer_fn(finish, 200)
end)
""" % GROCERIES)
    assert len(calls(log)) == 2
    assert obs["cmdline"] == "sort" and obs["notes"] == []           # the older answer made no noise


def test_an_answer_that_arrives_outside_normal_mode_waits_to_be_called_up(tmp_path):
    obs, _ = drive(tmp_path, [dict(EX, __delay_s__=0.3)], """
vimbot()
text(%s)
vim.cmd("VimBot delete every blank line")
keys("i")                                           -- the user starts typing meanwhile
once(noted("the answer is ready"), function()
  obs.mode_then = vim.api.nvim_get_mode().mode
  obs.buffer_then = vim.api.nvim_buf_get_lines(0, 0, -1, false)
  keys("<Esc>")
  once(function() return vim.api.nvim_get_mode().mode == "n" end, function()
    vim.cmd("VimBotLast")
    once(on_cmdline, finish)
  end)
end)
""" % GROCERIES)
    assert obs["mode_then"] == "i"                                     # no colon was typed into the text
    assert obs["buffer_then"] == ["milk", "", "eggs", "", "bread"]
    assert obs["cmdline"] == "g/^$/d" and obs["buffer"] == obs["buffer_then"]


def test_control_characters_are_set_as_text_and_never_typed(tmp_path):
    """Typed, the carriage return would act as Enter and run `:set tw=20` on the spot."""
    answer = {"type": "command", "mode": "keys", "command": ":set tw=20\rgqq",
              "paste": ':exe "normal! :set tw=20\rgqq"'}
    tab = dict(EX, command="s/a/\tb/", paste=":s/a/\tb/")
    obs, _ = drive(tmp_path, [answer, tab], """
vimbot()
text({ "one long line of words to wrap at twenty columns" })
vim.cmd("VimBot wrap this line at 20 columns")
once(on_cmdline, function()
  obs.first = { cmdline = vim.fn.getcmdline(), mode = vim.api.nvim_get_mode().mode,
                textwidth = vim.bo.textwidth, lines = vim.api.nvim_buf_line_count(0) }
  local notes = {}
  for _, win in ipairs(vim.api.nvim_list_wins()) do
    if vim.api.nvim_win_get_config(win).relative ~= "" then
      notes = vim.api.nvim_buf_get_lines(vim.api.nvim_win_get_buf(win), 0, -1, false)
    end
  end
  obs.first.notes = notes
  leave_cmdline()
  once(function() return vim.fn.getcmdtype() == "" end, function()
    vim.cmd("VimBot put a tab before b")
    once(on_cmdline, function()
      obs.textwidth = vim.bo.textwidth
      finish()
    end)
  end)
end)
""")
    first = obs["first"]
    assert first["cmdline"] == 'exe "normal! :set tw=20\rgqq"' and first["mode"] == "c"
    assert (first["textwidth"], first["lines"]) == (0, 1)             # nothing ran
    assert first["notes"] == [
        "keys: :set tw=20\rgqq",
        "note: the command holds control characters, shown as ^M, ^I and the like"]
    assert obs["cmdline"] == "s/a/\tb/" and obs["mode"] == "c"        # the tab completed nothing
    assert obs["textwidth"] == 0                                       # and leaving ran nothing
    assert obs["buffer"] == ["one long line of words to wrap at twenty columns"]


def test_the_users_settings_that_change_a_command_are_noted(tmp_path):
    obs, _ = drive(tmp_path, [dict(EX, command="%s/cat/dog/g", paste=":%s/cat/dog/g")], """
vimbot()
vim.o.gdefault, vim.o.ignorecase, vim.o.magic = true, true, false
text({ "cat and Cat" })
vim.cmd("VimBot replace cat with dog everywhere")
once(on_cmdline, finish)
""")
    assert obs["floats"] == [[
        "note: 'gdefault' is on, so a g flag on :s means the opposite of what was assumed",
        "note: 'ignorecase' is on, so a pattern also matches other capitalization",
        "note: 'magic' is off, so patterns are read differently than was assumed"]]
    assert obs["cmdline"] == "%s/cat/dog/g" and obs["buffer"] == ["cat and Cat"]


def test_the_note_window_closes_when_the_command_line_is_left(tmp_path):
    obs, _ = drive(tmp_path, [KEYS], """
vimbot()
text({ 'state("open")' }, { 1, 7 })
vim.cmd("VimBot change the text inside the quotes to done")
once(on_cmdline, function()
  leave_cmdline()
  once(function() return vim.fn.getcmdtype() == "" and #vim.api.nvim_list_wins() == 1 end, finish)
end)
""")
    assert obs["floats"] == [] and obs["buffer"] == ['state("open")']


def test_a_server_that_cannot_be_started_says_why(tmp_path):
    obs, _ = drive(tmp_path, [EX], """
vimbot({ server_cmd = { "/nonexistent/python3", P.fake } })
text({ "a" })
vim.cmd("VimBot do something")
once(noted("vimBot:"), finish)
""")
    assert obs["notes"] == ["vimBot: cannot start the tool server: /nonexistent/python3 is not an "
                            "executable"]


def test_a_server_that_stops_on_starting_says_why(tmp_path):
    obs, _ = drive(tmp_path, [EX], """
vimbot()
text({ "a" })
vim.cmd("VimBot do something")
once(noted("vimBot:"), finish)
""", script={"startup_exit": 3})
    assert obs["notes"] == ["vimBot: the tool server stopped (exit code 3): fake server: told not to "
                            "start (:VimBotLog shows the server's log)"]


def test_a_server_that_stops_is_started_again_by_the_next_request(tmp_path):
    obs, log = drive(tmp_path, [{"__exit__": 2}, EX], """
vimbot()
text(%s)
vim.cmd("VimBot delete every blank line")
once(noted("stopped"), function()
  vim.cmd("VimBot delete every blank line")
  once(on_cmdline, finish)
end)
""" % GROCERIES)
    assert obs["notes"] == ["vimBot: the tool server stopped (exit code 2): fake server: told to stop "
                            "(:VimBotLog shows the server's log)"]
    assert [m["method"] for m in log].count("initialize") == 2 and obs["cmdline"] == "g/^$/d"


def test_a_fault_inside_the_server_and_silence_both_end_in_a_message(tmp_path):
    obs, _ = drive(tmp_path, [{"__fault__": "Error executing tool vimBot_translate"},
                              {"__raw__": "not json"}], """
vimbot({ timeout_ms = 300 })
text({ "a" })
vim.cmd("VimBot do something")
once(noted("fault"), function()
  vim.cmd("VimBot do something")
  once(noted("did not answer"), function()
    obs.log = require("vimbot.client").status().log
    finish()
  end)
end)
""")
    assert obs["notes"][0] == ("vimBot: the tool server reported a fault: Error executing tool "
                               "vimBot_translate")
    # the second request got a line that is not JSON, which is logged, and then no answer
    assert obs["notes"][1] == ("vimBot: the tool server did not answer within 0.3 seconds "
                               "(:VimBotLog shows the server's log)")
    assert obs["log"] == ["unreadable line from the tool server: not json"]
    assert obs["cmdtype"] == ""


def test_an_answer_that_comes_after_its_time_ran_out_is_ignored(tmp_path):
    obs, _ = drive(tmp_path, [dict(EX, __delay_s__=0.5)], """
vimbot({ timeout_ms = 200 })
text(%s)
vim.cmd("VimBot delete every blank line")
once(noted("did not answer"), function()
  vim.defer_fn(finish, 600)                         -- the late answer has arrived by now
end)
""" % GROCERIES)
    assert len(obs["notes"]) == 1 and obs["cmdtype"] == ""


def test_the_settings_are_checked_and_the_server_is_this_repositorys(tmp_path):
    obs, _ = drive(tmp_path, [], """
local vimbot_module = require("vimbot")
obs.cmd = vimbot_module.server_cmd()
obs.typo = { pcall(vimbot_module.setup, { max_line = 5 }) }
obs.wrong = { pcall(vimbot_module.setup, { max_lines = "5" }) }
obs.list = { pcall(vimbot_module.setup, { server_cmd = "python3 server.py" }) }
vimbot_module.setup({ python = "/opt/python", endpoint = "http://127.0.0.1:9000", max_lines = 5 })
obs.set = vimbot_module.server_cmd()
finish()
""")
    server = str(REPO / "scripts" / "serve" / "mcp_server.py")
    assert obs["cmd"] == ["python3", server, "--endpoint", "http://127.0.0.1:8011"]
    assert obs["set"] == ["/opt/python", server, "--endpoint", "http://127.0.0.1:9000"]
    assert obs["typo"][0] is False and 'unknown option "max_line"' in obs["typo"][1]
    assert obs["wrong"][0] is False and 'option "max_lines" must be a number' in obs["wrong"][1]
    assert obs["list"][0] is False and 'option "server_cmd" must be a list' in obs["list"][1]


def test_the_server_can_be_started_ahead_of_the_first_request(tmp_path):
    obs, log = drive(tmp_path, [EX], """
vimbot({ autostart = true })
text(%s)
-- wait for the server to have logged the whole handshake: it writes a line a moment
-- after the plugin has sent it
once(function() return vim.fn.filereadable(P.log) == 1 and #vim.fn.readfile(P.log) == 2 end, function()
  obs.ready_before_asking = require("vimbot.client").status().ready
  vim.cmd("VimBot delete every blank line")
  once(on_cmdline, finish)
end)
""" % GROCERIES)
    assert obs["ready_before_asking"] is True and obs["cmdline"] == "g/^$/d"
    assert [m.get("method") for m in log] == ["initialize", "notifications/initialized", "tools/call"]


def test_a_bare_command_asks_for_the_instruction(tmp_path):
    obs, log = drive(tmp_path, [EX], """
vimbot()
text(%s)
vim.ui.input = function(options, on_reply)
  obs.prompt = options.prompt
  on_reply("delete every blank line")
end
vim.cmd("VimBot")
once(on_cmdline, finish)
""" % GROCERIES)
    assert obs["prompt"] == "vimBot: "
    assert calls(log)[0]["arguments"]["instruction"] == "delete every blank line"


@pytest.mark.parametrize("line", [
    r"caf\xe9",                # Latin-1, not UTF-8
    r"\xc0\xaf",               # an overlong slash
    r"\xed\xa0\x80",           # half of a surrogate pair
    r"\xf4\x90\x80\x80",       # past the last code point
    r"\xe2\x82",               # cut off in the middle
])
def test_text_that_is_not_utf8_is_not_sent(tmp_path, line):
    """The tool server reads UTF-8 and stops on anything else, so it must never get it."""
    obs, log = drive(tmp_path, [EX], """
vimbot()
text({ "%s" })
vim.cmd("VimBot fix the accent")
once(noted("UTF-8"), function()
  text({ "x" })                                     -- so what is written down is readable
  finish()
end)
""" % line)
    assert obs["notes"] == ["vimBot: this buffer is not valid UTF-8 text, so it cannot be sent"]
    assert log == []


def test_text_in_any_script_reaches_the_server_byte_for_byte(tmp_path):
    obs, log = drive(tmp_path, [EX], """
vimbot()
text({ "naïve 日本語 🎉", "" }, { 1, 7 })              -- on the first of the three-byte characters
vim.cmd("VimBot remove the emoji")
once(on_cmdline, finish)
""")
    assert calls(log)[0]["arguments"] == {
        "instruction": "remove the emoji", "buffer": "naïve 日本語 🎉\n\n",
        "cursor_line": 1, "cursor_col": 8}
    assert obs["cmdline"] == "g/^$/d"


def test_the_health_check_reports_what_is_missing(tmp_path):
    obs, _ = drive(tmp_path, [], """
require("vimbot").setup({ python = "/nonexistent/python3", server = P.fake,
                          endpoint = "http://127.0.0.1:1" })
vim.cmd("checkhealth vimbot")
once(function() return vim.api.nvim_buf_line_count(0) > 3 end, function()   -- the report is filled in later
  obs.report = table.concat(vim.api.nvim_buf_get_lines(0, 0, -1, false), "\\n")
  finish()
end)
""")
    report = obs["report"]
    assert "the tool server's interpreter is not executable: /nonexistent/python3" in report
    assert "nothing is listening where the model is served: 127.0.0.1:1" in report
    assert "the tool server's script is there: %s" % (HERE / "fake_server.py") in report
    assert "the tool server is not running: the first :VimBot starts it" in report


def test_the_plugins_code_holds_nothing_that_could_run_an_answer():
    """The promise is kept by what the code lacks: it sends one key, the colon that opens
    the command line, and calls nothing that executes a string."""
    sources = sorted(HERE.glob("lua/vimbot/*.lua")) + sorted(HERE.glob("plugin/*.lua"))
    assert [p.name for p in sources] == ["client.lua", "health.lua", "init.lua", "show.lua", "vimbot.lua"]
    code = "\n".join(re.sub(r"--.*", "", p.read_text(encoding="utf-8")) for p in sources)
    assert re.findall(r"nvim_feedkeys\(.*", code) == ['nvim_feedkeys(":", "n", false)']
    assert re.findall(r"vim\.cmd\b.*", code) == ["vim.cmd.redraw()"]
    for name in ("nvim_input", "nvim_command", "nvim_exec", "nvim_cmd", "nvim_paste", "nvim_put",
                 "nvim_parse_cmd", "vim.fn.feedkeys", "vim.fn.execute", "luaeval", "loadstring",
                 "nvim_call_function", "vim.fn.eval", "vim.fn.win_execute", "histadd"):
        assert name not in code, name
    # the only buffers it writes to are its own scratch buffers
    assert code.count("nvim_buf_set_lines(buf,") == code.count("nvim_buf_set_lines") == 2
    assert "nvim_buf_set_text" not in code


def test_the_real_tool_server_and_sandbox_behind_the_plugin(tmp_path):
    """The plugin against the served code itself: the SDK's framing, the round trip, the
    sample rule on real executions and the paste rendering. Only the model is scripted.
    Neovim stays in its box; the server runs outside, as it does in use, and bridge.py
    carries its standard input and output through the wall."""
    pytest.importorskip("mcp")
    if not (shutil.which("bwrap") and shutil.which("vim.basic")):
        pytest.skip("the sandbox needs bubblewrap and vim.basic")
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps({
        "direct": "ex: %s/plum/quince/g",
        "samples": ["ex: %s/plum/quince/g"] * 4 + ["ex: s/plum/quince/"] * 2
                   + ["ex: 2s/plum/quince/", "ex: s/Plum/quince/"],
        "question": " Should both lines that say plum change, or only one of them?",
        "turn2": 'keys: jfpcwquince<Esc>'}), encoding="utf-8")
    server = [sys.executable, str(HERE / "scripted_server.py"), str(answers)]
    with bridge.Bridge(server, log=str(tmp_path / "server.log")) as link:
        obs, _ = drive(tmp_path, [], """
vimbot({ server_cmd = { P.python, P.bridge, P.socket }, timeout_ms = 60000 })
text({ "fruit: plum", "jam: plum", "pages: 12" })
vim.ui.input = function(options, on_reply)
  obs.prompt = options.prompt
  on_reply("only the jam line")
end
vim.cmd("VimBot change plum to quince")
once(on_cmdline, finish)
""", patience_ms=60000, timeout=120, rw=[link.folder], socket=link.path)
    assert obs["prompt"] == "vimBot asks: Should both lines that say plum change, or only one of them? "
    assert obs["cmdline"] == 'exe "normal! jfpcwquince\\<Esc>"'
    assert obs["floats"] == [["keys: jfpcwquince<Esc>"]]
    assert obs["buffer"] == ["fruit: plum", "jam: plum", "pages: 12"]
