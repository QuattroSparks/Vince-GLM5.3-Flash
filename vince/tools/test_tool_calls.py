"""The tool-call rules of v2.4-v2.6 on the CPU: the end parser, the call streamer (each reply fed whole and in pieces
of 1, 3, 7 and 50 characters), the guard and the log line. No GPU and no running server:
    docker run --rm --entrypoint python3 -v "$PWD/vince/tools/test_tool_calls.py":/t.py:ro tensorfold-glm53:vince-v2.8 /t.py
"""
import json, os, sys, io, contextlib
from tensorfold.cuda.reply_text import parse_tool_calls as P, GlmCallStreamer, hide_tool_calls
from tensorfold.server import tools as T
ok = bad = 0
def check(label, got, want):
    global ok, bad
    if got == want: ok += 1
    else:
        bad += 1; print(f"FAIL {label}\n   got  {got!r}\n   want {want!r}")
def tool(name, props=None, noschema=False):
    f = {"name": name, "description": "x"}
    if not noschema: f["parameters"] = {"type": "object", "properties": props or {}}
    return {"type": "function", "function": f}
W = tool("get_weather", {"city": {"type": "string"}})
S = tool("session_search", {"query": {"type": "string"}})
U = tool("save", {"data": {}, "note": {"description": "free"}, "n": {"type": "integer"}, "ref": {"$ref": "#/nowhere"}})
N = tool("ping", noschema=True)
g = lambda _name, **a: "<tool_call>" + _name + "".join(f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in a.items()) + "</tool_call>"
def run(text, tools, **k):
    c, calls = P(text, tools, **k)
    return c, [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in calls or []]
def streamed(text, tools, step=7):
    """The calls a streamed reply gives: the streamer's, then the end parser's for what it skipped (as the server)."""
    s = GlmCallStreamer(tools)
    for i in range(step, len(text) + step, step):
        s.feed(text[:i])
    s.feed(text)
    calls = [*s.calls[:s.sent], *s.rest(tools)]
    return [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in calls]
def both(label, text, tools, content, calls):
    check(label + " [whole]", run(text, tools), (content, calls))
    for step in (1, 3, 7, 50, 10**6):
        check(f"{label} [streamed, step {step}]", streamed(text, tools, step), calls)

# unchanged behaviour
both("offered call", g("get_weather", city="Bari"), [W], "", [("get_weather", {"city": "Bari"})])
both("parallel calls", g("get_weather", city="Bari") + "\n" + g("get_weather", city="Rome"), [W], "",
     [("get_weather", {"city": "Bari"}), ("get_weather", {"city": "Rome"})])
both("unoffered call stays text (guard off)", "ok " + g("session_search", query="x"), [W],
     "ok " + g("session_search", query="x"), [])
both("malformed stays text (#2801)", "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Bari<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>", [W],
     "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Bari<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>", [])
both("no name stays text", "<tool_call><arg_key>city</arg_key><arg_value>Bari</arg_value></tool_call>", [W],
     "<tool_call><arg_key>city</arg_key><arg_value>Bari</arg_value></tool_call>", [])
check("JSON answer beside tools stays content", run('{"answer": 42}', [W]), ('{"answer": 42}', []))
check("no tools: text", P(g("get_weather", city="Bari"), []), (g("get_weather", city="Bari"), None))
check("one call a reply", run(g("get_weather", city="Bari") + g("get_weather", city="Rome"), [W], max_calls=1), ("", [("get_weather", {"city": "Bari"})]))
both("typed integer", g("save", n="5"), [U], "", [("save", {"n": 5})])
both("string keeps JSON-looking text", g("get_weather", city='{"a":1}'), [W], "", [("get_weather", {"city": '{"a":1}'})])
both("tool without a schema keeps text", g("ping", x='{"a":1}'), [N], "", [("ping", {"x": '{"a":1}'})])
both("undeclared key keeps text", g("get_weather", extra='[1,2]'), [W], "", [("get_weather", {"extra": "[1,2]"})])

# 1. untyped parameter (Mia 0105)
both("untyped: object", g("save", data='{"a":1,"b":[2,3]}', note="hello"), [U], "", [("save", {"data": {"a": 1, "b": [2, 3]}, "note": "hello"})])
both("untyped: array", g("save", data='[1,2]'), [U], "", [("save", {"data": [1, 2]})])
both("untyped: description alone, object", g("save", note='{"k":"v"}'), [U], "", [("save", {"note": {"k": "v"}})])
both("untyped: $ref nowhere, array", g("save", ref='["a"]'), [U], "", [("save", {"ref": ["a"]})])
both("untyped: scalar stays text", g("save", data='5'), [U], "", [("save", {"data": "5"})])
both("untyped: word stays text", g("save", data='hello'), [U], "", [("save", {"data": "hello"})])
both("untyped: quoted string stays text", g("save", data='"quoted"'), [U], "", [("save", {"data": '"quoted"'})])
both("untyped: true stays text", g("save", data='true'), [U], "", [("save", {"data": "true"})])
both("untyped: broken JSON stays text", g("save", data='{"a":1'), [U], "", [("save", {"data": '{"a":1'})])
both("untyped: padded object", g("save", data='\n {"a": 1}\n'), [U], "", [("save", {"data": {"a": 1}})])
both("untyped then typed", g("save", data='{"a":1}', n="7"), [U], "", [("save", {"data": {"a": 1}, "n": 7})])

# 2. a call after prose that quotes an opener (Mia 0103)
pre = "Qwen writes `<tool_call>{}` as its opener. "
both("call after quoted opener", pre + g("get_weather", city="Bari"), [W], pre.strip(), [("get_weather", {"city": "Bari"})])
pre2 = "The tag <tool_call> is used. "
both("JSON call after quoted opener", pre2 + '<tool_call>{"name":"get_weather","arguments":{"city":"Bari"}}</tool_call>', [W],
     pre2.strip(), [("get_weather", {"city": "Bari"})])
both("two quoted openers then a call", "a <tool_call> b <tool_call> c " + g("get_weather", city="Bari"), [W],
     "a <tool_call> b <tool_call> c", [("get_weather", {"city": "Bari"})])
both("quoted opener, then an unoffered call: text", pre + g("session_search", query="x"), [W],
     pre + g("session_search", query="x"), [])
quoting = g("save", note="example: " + g("get_weather", city="Rome"))
check("a call quoted inside a value is never invoked", run(quoting, [U, W])[1], [])
check("a call quoted inside a value is never invoked [streamed]", streamed(quoting, [U, W]), [])
quoting_json = '<tool_call>{"name":"save","arguments":{"note":"use <tool_call>{\\"name\\":\\"get_weather\\",\\"arguments\\":{\\"city\\":\\"Rome\\"}}</tool_call> ok"}}</tool_call>'
check("a JSON call quoting a call invokes nothing quoted", [n for n, _ in run(quoting_json, [U, W])[1] if n == "get_weather"], [])
check("... streamed", [n for n, _ in streamed(quoting_json, [U, W]) if n == "get_weather"], [])
check("an open brace before a later opener: no retry", run("<tool_call>{ " + g("get_weather", city="Bari"), [W])[1], [])

# 3. the guard with tools offered (Mia 0111 / 0116)
r = []
check("guard: unoffered call hidden beside text", run("ok " + g("session_search", query="x"), [W], guard=True, rejects=r), ("ok", []))
check("guard: reject record", [(x["reason"], x["name"], x["fate"]) for x in r], [("unknown_tool_name", "session_search", "hidden (guard)")])
check("guard: unoffered hidden, offered kept", run(g("session_search", query="x") + g("get_weather", city="Bari"), [W], guard=True),
      ("", [("get_weather", {"city": "Bari"})]))
r = []
check("guard: a reply that would be empty keeps its calls", run(g("session_search", query="x"), [W], guard=True, rejects=r),
      (g("session_search", query="x"), []))
check("guard: its record says kept", [x["fate"] for x in r], ["kept as text (the reply would be empty)"])
mal = "<tool_call><arg_key>city</arg_key><arg_value>Bari</arg_value></tool_call>"
r = []
check("guard: malformed stays text", run("ok " + mal, [W], guard=True, rejects=r), ("ok " + mal, []))
check("guard: malformed record", [(x["reason"], x["fate"]) for x in r], [("malformed", "kept as text")])
check("guard: offered calls untouched", run(g("get_weather", city="Bari"), [W], guard=True), ("", [("get_weather", {"city": "Bari"})]))
r = []
run("ok " + g("session_search", query="x"), [W], rejects=r)
check("guard off: record says kept", [(x["reason"], x["fate"]) for x in r], [("unknown_tool_name", "kept as text")])

# 4. the guard on a request without tools
hist = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "a", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "r"}]
plain = [{"role": "user", "content": "x"}]
os.environ.pop("TF_TOOL_CALL_GUARD", None)
check("guard off: messages as sent", T.with_guard_note(hist, []) is hist, True)
os.environ["TF_TOOL_CALL_GUARD"] = "1"
check("guard on, history with calls, no tools: note", T.with_guard_note(hist, [])[-1], {"role": "system", "content": T.GUARD_NOTE})
check("guard on: the caller's list is not changed", len(hist), 3)
check("guard on, tools offered: as sent", T.with_guard_note(hist, [W]) is hist, True)
check("guard on, no tool history: as sent", T.with_guard_note(plain, []) is plain, True)
os.environ["TF_TOOL_CALL_GUARD"] = "0"
check("guard 0: off", T.tool_call_guard(), False)
os.environ["TF_GLM_TOOL_CALL_GUARD"] = "1"
check("this recipe's name turns it on", T.tool_call_guard(), True)
os.environ["TF_GLM_TOOL_CALL_GUARD"] = "0"
check("and off", T.tool_call_guard(), False)
check("hide: whole block", hide_tool_calls("a " + g("x", k="v") + " b", finished=True), "a  b")
check("hide: unclosed tail", hide_tool_calls("a <tool_call>x<arg_key>", finished=True), "a ")
check("hide: partial opener held while streaming", hide_tool_calls("a <tool_", finished=False), "a ")

# 5. the log line
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    T.log_rejected_calls([{"reason": "unknown_tool_name", "name": "session_search", "text": "<tool_call>secret</tool_call>", "fate": "kept as text"}], offered=23, thinking=True)
check("log line", buf.getvalue(), "[tensorfold] tool call rejected: unknown_tool_name ['session_search'] (23 tools offered) thinking=True; kept as text\n")
os.environ["TF_GLM_TOOL_CALL_DEBUG"] = "1"
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    T.log_rejected_calls([{"reason": "malformed", "name": "", "text": "<tool_call>line1\nline2</tool_call>", "fate": "kept as text"}], offered=1, thinking=False)
check("debug adds one escaped line", buf.getvalue().count("\n"), 2)
check("debug holds the envelope", "line1\\nline2" in buf.getvalue(), True)
print(f"{ok} passed, {bad} failed")
sys.exit(1 if bad else 0)
