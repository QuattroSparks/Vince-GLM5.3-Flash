#!/usr/bin/env python3
"""Main-stream idle time of a traced prompt: between which of its kernels the main stream stood still (it was
waiting for the side stream: an exchange chain or a front), and what the side stream ran meanwhile.
pf_main_gaps.py TRACE.sqlite"""
import bisect, collections, sqlite3, sys
c = sqlite3.connect(sys.argv[1])
names = dict(c.execute("select id, value from StringIds"))
rows = c.execute("select start, end, shortName, streamId from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
by = collections.defaultdict(list)
for s, e, n, st in rows: by[st].append((s, e, names[n]))
main = max(by, key=lambda st: sum(e - s for s, e, _ in by[st]))
side = sorted(x for st in by if st != main for x in by[st]); ss = [x[0] for x in side]
m = by[main]; t0 = m[0][0]; wall = (max(e for _, e, _ in m) - t0) * 1e-9
agg = collections.defaultdict(lambda: [0, 0.0, collections.Counter()]); ce = m[0][1]; last = m[0][2]; total = 0.0
for s, e, k in m[1:]:
    if s - ce > 20_000:                                   # over 20 us
        d = (s - ce) * 1e-9; total += d
        key = (last, k); agg[key][0] += 1; agg[key][1] += d
        i = max(0, bisect.bisect_left(ss, ce) - 1)
        while i < len(side) and side[i][0] < s:
            ov = min(side[i][1], s) - max(side[i][0], ce)
            if ov > 0: agg[key][2][side[i][2]] += ov * 1e-9
            i += 1
    if e >= ce: ce, last = e, k
print(f"main stream {main}: wall {wall:.3f} s, idle in gaps over 20 us {total:.3f} s ({100 * total / wall:.1f}%)")
print(f"{'s':>7s} {'count':>6s} {'ms each':>8s}  main stream idle between -> then; side stream meanwhile (s)")
for (a, b), (n, sec, sd) in sorted(agg.items(), key=lambda x: -x[1][1])[:16]:
    top = ", ".join(f"{k[:18]} {v:.3f}" for k, v in sd.most_common(4))
    print(f"{sec:7.3f} {n:6d} {1e3 * sec / n:8.2f}  {a[:26]} -> {b[:26]}; {top}")
# what the side stream spends, in order of its chains: wait_kernel durations by size class
w = [(e - s) * 1e-6 for st in by if st != main for s, e, k in by[st] if k == "wait_kernel"]
w.sort()
if w:
    print(f"\nside streams' wait_kernel: {len(w)} calls, {sum(w) / 1e3:.3f} s; median {w[len(w) // 2]:.2f} ms, p90 {w[int(len(w) * .9)]:.2f} ms, "
          f"max {w[-1]:.2f} ms; over 2 ms: {sum(1 for x in w if x > 2)} calls = {sum(x for x in w if x > 2) / 1e3:.3f} s")
