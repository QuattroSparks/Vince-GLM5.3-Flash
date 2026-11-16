#!/usr/bin/env python3
"""A reply being written (stream A) while a second, cold prompt arrives (B, SIZE tokens, max_tokens 1):
A's tok/s before, during and after B's prefill, and B's prefill rate.   mixed.py SIZE SEED [A_TOKENS=900]"""
import json, sys, threading, time, urllib.request
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import bench_prefill as B
URL, MODEL = "http://127.0.0.1:8000", "GLM-5.3-Flash-EXL3"
size, seed = int(sys.argv[1]), int(sys.argv[2]); atok = int(sys.argv[3]) if len(sys.argv) > 3 else 900
def health():
    with urllib.request.urlopen(URL + "/health", timeout=5) as r: return json.load(r)
for _ in range(150):
    if health()["requests_running"] == 0: break
    time.sleep(2)
stamps = []
def a():
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": f"Write a long, detailed story about a lighthouse keeper who discovers a secret map. (run {seed})"}],
                       "max_tokens": atok, "temperature": 0, "stream": True, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(URL + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if line.startswith("data:") and line[5:].strip() != "[DONE]":
                ch = json.loads(line[5:]).get("choices") or []
                if ch and (ch[0].get("delta") or {}).get("content"):
                    stamps.append(time.perf_counter())
text = B.prompt_text(size, seed)
ta = threading.Thread(target=a); ta.start()
while len(stamps) < 150: time.sleep(0.05)          # A is well under way
b0 = time.perf_counter(); rb = B.run(URL, MODEL, text); b1 = time.perf_counter()
ta.join()
def rate(lo, hi):
    n = sum(1 for s in stamps if lo <= s < hi); return n / max(hi - lo, 1e-9), n
r_before, _ = rate(stamps[20], b0); r_during, n_during = rate(b0, b1); r_after, _ = rate(b1, stamps[-1])
gaps = [y - x for x, y in zip(stamps, stamps[1:]) if b0 <= x < b1]
ptok = (rb[2] or {}).get("prompt_tokens", size)
print(f"B {ptok} tokens: prefill {b1 - b0:.2f} s = {ptok / (b1 - b0):,.0f} tok/s beside a writing stream | A chunks/s (about tokens): before {r_before:.1f}, during {r_during:.1f} "
      f"({n_during} in {b1 - b0:.1f} s, longest pause {max(gaps) * 1e3 if gaps else 0:.0f} ms), after {r_after:.1f}")
