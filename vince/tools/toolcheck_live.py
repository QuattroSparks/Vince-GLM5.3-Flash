#!/usr/bin/env python3
"""Tool calls against the running server, whole and streamed (temperature 0, thinking off unless --think):
an offered call, an untyped parameter given an object, a call after prose that quotes the markup, a call to a tool
the request does not offer, and a turn sent without tools after a history that called them. The last two are where
TF_GLM_TOOL_CALL_GUARD=1 acts; the script reports what came back and, with --expect-guard on|off, checks it.
Usage: toolcheck_live.py [--url http://127.0.0.1:8000] [--expect-guard on|off] [--think]"""
import argparse, json, sys, http.client, urllib.parse

MODEL = "GLM-5.3-Flash-EXL3"
ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--expect-guard", choices=("on", "off"))
ap.add_argument("--think", action="store_true")
A = ap.parse_args()
U = urllib.parse.urlparse(A.url)


def ask(messages, tools=None, stream=False, **extra):
    body = dict(model=MODEL, messages=messages, max_tokens=700, temperature=0, stream=stream,
                chat_template_kwargs={"enable_thinking": A.think}, **extra)
    if tools is not None:
        body["tools"] = tools
    c = http.client.HTTPConnection(U.hostname, U.port, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if not stream:
        j = json.loads(r.read())
        if "choices" not in j:
            return dict(error=j)
        m = j["choices"][0]["message"]
        return dict(content=m.get("content") or "", calls=[(t["function"]["name"], t["function"]["arguments"]) for t in m.get("tool_calls") or []],
                    finish=j["choices"][0]["finish_reason"])
    content, calls, finish = "", {}, None
    for line in r:
        if not line.startswith(b"data: "):
            continue
        d = line[6:].strip()
        if d == b"[DONE]":
            break
        j = json.loads(d)
        if "choices" not in j:
            return dict(error=j)
        for ch in j.get("choices") or []:
            delta = ch.get("delta") or {}
            content += delta.get("content") or ""
            for t in delta.get("tool_calls") or []:
                slot = calls.setdefault(t["index"], ["", ""])
                slot[0] = (t.get("function") or {}).get("name") or slot[0]
                slot[1] += (t.get("function") or {}).get("arguments") or ""
            finish = ch.get("finish_reason") or finish
    return dict(content=content, calls=[tuple(v) for _, v in sorted(calls.items())], finish=finish)


def tool(name, desc, props, required=()):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": list(required)}}}


WEATHER = tool("get_weather", "Current weather for a city.", {"city": {"type": "string"}}, ["city"])
SEARCH = tool("session_search", "Search earlier sessions.", {"query": {"type": "string"}}, ["query"])
SAVE = tool("save_record", "Save a record.", {"record": {"description": "The record to save, as a JSON object."},
                                               "tags": {}}, ["record"])
HISTORY = [{"role": "user", "content": "Search my earlier sessions for 'lighthouse'."},
           {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {
               "name": "session_search", "arguments": json.dumps({"query": "lighthouse"})}}]},
           {"role": "tool", "tool_call_id": "call_1", "content": "No results. Try another query."},
           {"role": "user", "content": "Search again, this time for 'harbor'. Use the session_search tool."}]
ok = bad = 0


def check(label, cond, got):
    global ok, bad
    ok, bad = ok + bool(cond), bad + (not cond)
    print(("PASS " if cond else "FAIL ") + label + ("" if cond else f"\n     got {json.dumps(got, ensure_ascii=False)[:600]}"))


def note(label, got):
    print(f"note {label}: {json.dumps(got, ensure_ascii=False)[:400]}")


for stream in (False, True):
    how = "streamed" if stream else "whole"
    r = ask([{"role": "user", "content": "What is the weather in Bari? Use the tool."}], [WEATHER], stream)
    check(f"offered call [{how}]", [n for n, _ in r.get("calls", [])] == ["get_weather"] and json.loads(r["calls"][0][1]).get("city") == "Bari"
          and r["finish"] == "tool_calls" and "<tool_call>" not in r["content"], r)

    r = ask([{"role": "user", "content": 'Save this record with save_record: name "Ada", year 1843, and tags "a" and "b".'}], [SAVE], stream)
    args = json.loads(r["calls"][0][1]) if r.get("calls") else {}
    check(f"untyped parameter is an object, not a string of JSON [{how}]", isinstance(args.get("record"), dict), r)
    if "tags" in args:
        check(f"untyped tags is an array [{how}]", isinstance(args["tags"], list), r)

    r = ask([{"role": "user", "content": "First write exactly this sentence: GLM marks a call with `<tool_call>` in its reply. "
             "Then, in the same reply, call get_weather for Bari."}], [WEATHER], stream)
    if "<tool_call>" in r.get("content", "") or r.get("calls"):
        quoted = "`<tool_call>`" in r["content"]
        check(f"a call after prose that quotes the opener is the call [{how}]" + ("" if quoted else " (the model did not quote it: not exercised)"),
              [n for n, _ in r["calls"]] == ["get_weather"] and r["finish"] == "tool_calls"
              and r["content"].count("<tool_call>") == (1 if quoted else 0), r)
    else:
        note(f"quoted opener [{how}]: the model wrote no call", r)

    # a call to a tool the request does not offer (other tools are offered)
    r = ask(HISTORY, [WEATHER], stream)
    markup = "<tool_call>" in r.get("content", "")
    note(f"unoffered tool, other tools offered [{how}]", r)
    if A.expect_guard == "on":
        check(f"guard on: no markup unless the reply would be empty [{how}]", not markup or r["content"].strip().startswith("<tool_call>"), r)
    elif A.expect_guard == "off" and markup:
        check(f"guard off: the unoffered call stays text, never a call [{how}]", not r["calls"], r)

    # a turn sent without tools after a history that called them
    for label, extra, tools in (("no tools sent", {}, None), ('tool_choice "none"', {"tool_choice": "none"}, [SEARCH])):
        r = ask(HISTORY, tools, stream, **extra)
        markup = "<tool_call>" in r.get("content", "") or "</tool_call>" in r.get("content", "")
        note(f"{label} [{how}]", r)
        if "error" in r:
            check(f"{label}: the request is answered [{how}]", False, r)
        elif A.expect_guard == "on":
            check(f"guard on: {label}: no markup in the reply [{how}]", not markup and not r["calls"], r)
        elif A.expect_guard == "off":
            check(f"guard off: {label}: no call is returned [{how}]", not r["calls"], r)

print(f"{ok} passed, {bad} failed")
sys.exit(1 if bad else 0)
