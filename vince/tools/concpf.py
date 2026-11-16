#!/usr/bin/env python3
"""c prompts of ~SIZE tokens at once, max_tokens 1: aggregate prefill rate and the server counters that moved.
concpf.py C SIZE SEED [STAGGER_S]"""
import json, sys, threading, time, urllib.request
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import bench_prefill as B
URL, MODEL = "http://127.0.0.1:8000", "GLM-5.3-Flash-EXL3"
def health():
    with urllib.request.urlopen(URL + "/health", timeout=5) as r: return json.load(r)
def idle():
    for _ in range(150):
        if health()["requests_running"] == 0: return
        time.sleep(2)
    sys.exit("busy")
c, size, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); stagger = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
texts = [B.prompt_text(size, seed * 100 + i) for i in range(c)]
idle(); B.run(URL, MODEL, B.prompt_text(200, seed - 1)); idle()
h0 = health(); res = [None] * c
def one(i):
    time.sleep(stagger * i); res[i] = B.run(URL, MODEL, texts[i])
t0 = time.time(); ts = [threading.Thread(target=one, args=(i,)) for i in range(c)]
[t.start() for t in ts]; [t.join() for t in ts]; wall = time.time() - t0; h1 = health()
d = lambda k: h1[k] - h0[k]
mp0, mp1 = h0.get("multi_prefill", {}), h1.get("multi_prefill", {})
m = lambda k: mp1.get(k, 0) - mp0.get(k, 0)
tok = d("prompt_tokens_total")
print(f"c{c} x {size}: {tok} prompt tokens in {wall:.2f} s = {tok / wall:,.0f} tok/s aggregate; server prefill s +{d('prefill_seconds_total'):.2f}, "
      f"decode s +{d('decode_seconds_total'):.2f}, rounds +{d('rounds_total')}, cached +{d('cached_tokens_total')}; "
      f"grouped chunks +{m('chunks')} pieces +{m('pieces')} rows +{m('rows')}; each request s: {[round(r[1], 2) for r in res]}")
