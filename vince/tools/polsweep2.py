#!/usr/bin/env python3
"""Draft policy sweep per request (tf_policy), greedy, thinking off: tokens over the server's own decode seconds,
rounds, tokens a round, drafted and accepted; the reply's hash must not change with the policy.
polsweep2.py POL1,POL2,... [TOKENS=400] [REPS=2]"""
import json, sys, time, urllib.request
PROMPTS = {
 "story": "Write a long, detailed story about a lighthouse keeper who discovers a secret map.",
 "prose": "Explain how a hash map works, including hashing, collisions, resizing and typical complexity. Write several detailed paragraphs.",
 "code": "Write a Python module implementing a thread-safe LRU cache with TTL support, with docstrings and tests.",
}
pols = sys.argv[1].split(","); n = int(sys.argv[2]) if len(sys.argv) > 2 else 400; reps = int(sys.argv[3]) if len(sys.argv) > 3 else 2
def health():
    with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5) as r: return json.load(r)
def ask(prompt, pol):
    while health()["requests_running"]: time.sleep(1)
    body = {"model": "GLM-5.3-Flash-EXL3", "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    if pol == "serial": body["draft"] = False
    elif pol != "default": body["tf_policy"] = pol
    h0 = health()
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r: d = json.load(r)
    h1 = health(); t = d.get("runtime") or {}
    return dict(tok=d["usage"]["completion_tokens"], rounds=h1["rounds_total"] - h0["rounds_total"], dec=h1["decode_seconds_total"] - h0["decode_seconds_total"],
                drafted=h1["drafted_total"] - h0["drafted_total"], accepted=h1["accepted_total"] - h0["accepted_total"], sha=t.get("token_sha") or hash(d["choices"][0]["message"].get("content")))
for kind, prompt in PROMPTS.items():
    ref = None
    for pol in pols:
        rs = [ask(prompt, pol) for _ in range(reps)]
        r = min(rs, key=lambda x: x["dec"])                      # the faster of the runs
        ref = ref or r["sha"]
        print(f"{kind:6s} {pol:14s} {r['tok'] / r['dec']:6.1f} tok/s in decode  rounds {r['rounds']:4d}  tok/round {r['tok'] / r['rounds']:.2f}  ms/round {1e3 * r['dec'] / r['rounds']:.1f}  "
              f"drafted/round {r['drafted'] / r['rounds']:.2f}  accepted {100 * r['accepted'] / max(r['drafted'], 1):.0f}%  {'same reply' if r['sha'] == ref else 'DIFFERENT REPLY'}", flush=True)
