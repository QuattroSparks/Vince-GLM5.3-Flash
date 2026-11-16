#!/usr/bin/env python3
"""One greedy request (thinking off), streamed: time to first token, tok/s whole and after the first token, and the
server's own rounds and ms a round.   ask.py NAME PROMPT TOKENS [REPS=1]"""
import json, sys, time, urllib.request
name, prompt, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); reps = int(sys.argv[4]) if len(sys.argv) > 4 else 1
def health():
    with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5) as r: return json.load(r)
for rep in range(reps):
    while health()["requests_running"]: time.sleep(1)
    h0 = health(); t0 = time.perf_counter(); first = None; usage = None
    body = json.dumps({"model": "GLM-5.3-Flash-EXL3", "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0,
                       "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]": continue
            o = json.loads(line[5:]); ch = o.get("choices") or []
            if first is None and ch and (ch[0].get("delta") or {}).get("content"): first = time.perf_counter() - t0
            if o.get("usage"): usage = o["usage"]
    dt = time.perf_counter() - t0; h1 = health(); tok = usage["completion_tokens"]; rounds = h1["rounds_total"] - h0["rounds_total"]
    dec = h1["decode_seconds_total"] - h0["decode_seconds_total"]; pf = h1["prefill_seconds_total"] - h0["prefill_seconds_total"]
    print(f"{name}: {tok} tokens in {dt:.3f} s = {tok / dt:.1f} tok/s whole; first token {1e3 * first:.0f} ms; rounds {rounds} ({tok / rounds:.2f} tokens a round), "
          f"server decode {dec:.3f} s = {1e3 * dec / rounds:.2f} ms a round; server prefill {1e3 * pf:.0f} ms; cached {(usage.get('prompt_tokens_details') or {}).get('cached_tokens')}")
