#!/usr/bin/env python3
"""Prefill attribution from an nsys sqlite export of one traced prompt on rank 0 (TF_GLM_PF_NSYS=1,
TF_GLM_PF_TRACE_MIN=N): where the GPU is busy, where it idles and what it was waiting to start.
pf_trace_an.py TRACE.sqlite [TOKENS]"""
import collections, sqlite3, sys
c = sqlite3.connect(sys.argv[1]); tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 0
names = dict(c.execute("select id, value from StringIds"))
rows = c.execute("select start, end, shortName, streamId from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
if not rows: sys.exit("no kernels in the trace")
t0, t1 = rows[0][0], max(r[1] for r in rows); wall = (t1 - t0) * 1e-9
def union(iv):
    iv = sorted(iv); tot = 0; cs, ce = iv[0]
    for s, e in iv[1:]:
        if s > ce: tot += ce - cs; cs, ce = s, e
        else: ce = max(ce, e)
    return (tot + ce - cs) * 1e-9
by_stream = collections.defaultdict(list)
for s, e, n, st in rows: by_stream[st].append((s, e))
main = max(by_stream, key=lambda st: sum(e - s for s, e in by_stream[st]))
busy_all = union([(r[0], r[1]) for r in rows]); busy_main = union(by_stream[main])
print(f"{len(rows)} kernels on streams {sorted(by_stream)}; capture {wall:.3f} s" + (f" = {tokens / wall:,.0f} tok/s" if tokens else ""))
print(f"GPU busy on any stream {busy_all:.3f} s ({100 * busy_all / wall:.1f}%), idle {wall - busy_all:.3f} s; main stream {main} busy {busy_main:.3f} s ({100 * busy_main / wall:.1f}%)")
for st in sorted(by_stream, key=lambda s: -sum(e - s for s, e in by_stream[s])):
    print(f"  stream {st}: {len(by_stream[st])} kernels, busy {union(by_stream[st]):.3f} s")
# time by kernel
by = collections.defaultdict(lambda: [0, 0.0, collections.Counter()])
for s, e, n, st in rows:
    k = names[n]; by[k][0] += 1; by[k][1] += (e - s) * 1e-9; by[k][2][st] += 1
print(f"\n{'s':>7s} {'%wall':>6s} {'calls':>7s} {'us/call':>9s}  kernel (streams)")
for k, (n, sec, sts) in sorted(by.items(), key=lambda x: -x[1][1])[:32]:
    print(f"{sec:7.3f} {100 * sec / wall:6.1f} {n:7d} {1e6 * sec / n:9.1f}  {k[:70]} {dict(sts) if len(sts) > 1 or main not in sts else ''}")
print(f"{sum(v[1] for v in by.values()):7.3f} sum of kernel durations (overlapping streams counted twice)")
# idle gaps on ALL streams: what ran before, what started after
iv = sorted(rows, key=lambda r: r[0]); gaps = []; ce = iv[0][1]; last = names[iv[0][2]]
ends = sorted(rows, key=lambda r: r[1])
for s, e, n, st in iv[1:]:
    if s > ce: gaps.append(((s - ce) * 1e-9, last, names[n], (ce - t0) * 1e-9))
    if e >= ce: ce, last = e, names[n]
tot = sum(g[0] for g in gaps)
print(f"\nidle gaps (no stream busy): {len(gaps)}, {tot:.3f} s in all; over 1 ms: {sum(1 for g in gaps if g[0] > 1e-3)} = {sum(g[0] for g in gaps if g[0] > 1e-3):.3f} s; "
      f"100 us - 1 ms: {sum(1 for g in gaps if 1e-4 < g[0] <= 1e-3)} = {sum(g[0] for g in gaps if 1e-4 < g[0] <= 1e-3):.3f} s; under 100 us: {sum(g[0] for g in gaps if g[0] <= 1e-4):.3f} s")
agg = collections.defaultdict(lambda: [0, 0.0])
for d, before, after, at in gaps:
    key = (before[:38], after[:38]); agg[key][0] += 1; agg[key][1] += d
print(f"{'s':>7s} {'count':>6s} {'us each':>8s}  idle between (kernel that ended -> kernel that started)")
for (b, a), (n, sec) in sorted(agg.items(), key=lambda x: -x[1][1])[:28]:
    print(f"{sec:7.3f} {n:6d} {1e6 * sec / n:8.0f}  {b} -> {a}")
print("\nlargest gaps:")
for d, before, after, at in sorted(gaps, reverse=True)[:14]:
    print(f"  {1e3 * d:8.2f} ms at {at:7.3f} s  {before[:40]} -> {after[:40]}")
# main-stream-only idle while a side stream works (the main stream waits for a side stream)
side = sorted((s, e) for st in by_stream if st != main for s, e in by_stream[st])
mi = sorted(by_stream[main]); wait = 0.0; ce = mi[0][1]
import bisect
ss = [x[0] for x in side]
for s, e in mi[1:]:
    if s > ce:
        i = bisect.bisect_left(ss, ce); cover = 0; j = max(0, i - 1)
        while j < len(side) and side[j][0] < s:
            cover += max(0, min(side[j][1], s) - max(side[j][0], ce)); j += 1
        wait += min(cover, s - ce) * 1e-9
    ce = max(ce, e)
print(f"\nmain stream idle while a side stream was busy: about {wait:.3f} s (the main stream waiting on exchanges / side work)")
