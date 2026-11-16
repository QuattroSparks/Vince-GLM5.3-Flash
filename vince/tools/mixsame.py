#!/usr/bin/env python3
"""Same replies when a prompt is filled BESIDE a stream that is writing: each reference prompt (ref_test's: short,
6k, 20k, 33k, thinking) is sent while a long greedy story is being written; its reply must equal the saved solo
reference, and the story must equal the story written alone. Needs no_reuse=1.   mixsame.py REF.json"""
import json, sys, threading, time, urllib.request
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import ref_test as R
ref = json.load(open(sys.argv[1]))
STORY = [{"role": "user", "content": "Write a very long, detailed story about a cartographer who maps a city that changes every night."}]
def health():
    with urllib.request.urlopen(R.URL + "/health", timeout=5) as r: return json.load(r)
def idle():
    for _ in range(300):
        if health()["requests_running"] == 0: return
        time.sleep(2)
    sys.exit("busy")
idle(); solo = R.ask(STORY, 1400, False)
bad = 0
for name, messages, mt, thinking in R.PROMPTS:
    idle(); got = {}
    def writer(): got["story"] = R.ask(STORY, 1400, False)
    t = threading.Thread(target=writer); t.start()
    time.sleep(2.5)                                    # the story is being written
    h = health(); beside = h["streams"]["decoding"]
    r = R.ask(messages, mt, thinking); t.join()
    same = (r["content"], r["reasoning"]) == (ref[name]["content"], ref[name]["reasoning"])
    story_same = (got["story"]["content"], got["story"]["reasoning"]) == (solo["content"], solo["reasoning"])
    bad += (not same) + (not story_same)
    print(f"{name}: {'same' if same else 'DIFFERENT'} as solo ({r['seconds']:.1f} s beside {beside} writing stream), story {'same' if story_same else 'DIFFERENT'}", flush=True)
print("BESIDE A WRITER == SOLO" if not bad else f"{bad} DIFFERENT")
