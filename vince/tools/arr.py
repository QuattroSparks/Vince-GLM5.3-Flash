#!/usr/bin/env python3
"""Cold prompts of the given sizes arriving STAGGER seconds apart (in the order given), max_tokens 1 each:
when each one's first token came, and the server's chunk counters.   arr.py SEED 16384,512,512,512 [STAGGER=0.05]"""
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
seed = int(sys.argv[1]); sizes = [int(x) for x in sys.argv[2].split(",")]; stagger = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
texts = [B.prompt_text(s, seed * 100 + i) for i, s in enumerate(sizes)]
idle(); B.run(URL, MODEL, B.prompt_text(200, seed - 1)); idle()
h0 = health(); res = [None] * len(sizes); t0 = time.perf_counter()
def one(i):
    time.sleep(stagger * i); r = B.run(URL, MODEL, texts[i]); res[i] = time.perf_counter() - t0
ts = [threading.Thread(target=one, args=(i,)) for i in range(len(sizes))]
[t.start() for t in ts]; [t.join() for t in ts]; wall = time.perf_counter() - t0; h1 = health()
mp0, mp1 = h0.get("multi_prefill", {}), h1.get("multi_prefill", {}); m = lambda k: mp1.get(k, 0) - mp0.get(k, 0)
tok = h1["prompt_tokens_total"] - h0["prompt_tokens_total"]
print(f"{sys.argv[2]}: {tok} tokens, all in {wall:.2f} s ({tok / wall:,.0f} tok/s); done at s: {[round(x, 2) for x in res]}; grouped chunks +{m('chunks')} pieces +{m('pieces')} rows +{m('rows')}")
