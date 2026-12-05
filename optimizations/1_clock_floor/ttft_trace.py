"""Summarise a vLLM torch-profiler chrome trace (worker process): per forward step, GPU busy vs span, launch gaps, host API time.
  python optimizations/1_clock_floor/ttft_trace.py trace.json[.gz]
A step = kernels between two idle gaps > 2 ms on the GPU timeline (3 profiled requests -> 3 steps with the prefill)."""
import collections, gzip, json, sys
f = sys.argv[1]; d = json.load(gzip.open(f) if f.endswith(".gz") else open(f))
ev = d["traceEvents"]
k = sorted((e for e in ev if e.get("cat") == "kernel"), key=lambda e: e["ts"])
rt = [e for e in ev if e.get("cat") == "cuda_runtime"]
print(f"{len(k)} kernels, {len(rt)} runtime API calls")
steps, cur = [], [k[0]]
for e in k[1:]:
    if e["ts"] - (cur[-1]["ts"] + cur[-1]["dur"]) > 2000: steps.append(cur); cur = [e]
    else: cur.append(e)
steps.append(cur)
for i, s in enumerate(steps):
    t0, t1 = s[0]["ts"], s[-1]["ts"] + s[-1]["dur"]; busy = sum(e["dur"] for e in s)
    gaps = sorted(((b["ts"] - (a["ts"] + a["dur"]), a["name"][:40], b["name"][:40]) for a, b in zip(s, s[1:])), reverse=True)
    big = [g for g in gaps if g[0] > 100]
    print(f"step {i}: {len(s)} kernels, span {(t1-t0)/1e3:.2f} ms, kernel busy {busy/1e3:.2f} ms, idle {(t1-t0-busy)/1e3:.2f} ms; gaps >100us: {len(big)} totalling {sum(g[0] for g in big)/1e3:.2f} ms")
    for g in gaps[:4]: print(f"    gap {g[0]:8.0f} us  after {g[1]} -> before {g[2]}")
    r = collections.defaultdict(lambda: [0, 0.0])
    for e in rt:
        if t0 - 20000 <= e["ts"] <= t1: r[e["name"]][0] += 1; r[e["name"]][1] += e["dur"]
    for n, (c, t) in sorted(r.items(), key=lambda x: -x[1][1])[:6]: print(f"    API {n:34s} x{c:4d} total {t/1e3:7.2f} ms")
    names = collections.defaultdict(float)
    for e in s: names[e["name"][:60]] += e["dur"]
    for n, t in sorted(names.items(), key=lambda x: -x[1])[:5]: print(f"    kernel {n:60s} {t/1e3:6.2f} ms")
