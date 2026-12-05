#!/usr/bin/env python3
"""Two extra tables for the multi-GPU run. Reads matrix/s{1,2}; writes two CSVs into R.
A. Background decoders (D = 4): ITL p50/p99 and the longest stall the reload causes them (stall_ms), per cell and point.
B. KV-Bench reload trace (n = 128..3072): probe TTFT per cell and n; off cells = recompute -> break-even per PP."""
import csv, glob, os, sys, statistics as st, collections
R = sys.argv[1] if len(sys.argv) > 1 else "results/pp"   # folder box_run.sh wrote (default results/pp)
med = lambda v: round(st.median(v), 1) if v else ""

# A. one itl_*.csv per cell/session/part (p50/p99 over the decoders' tokens); stall_ms is on the reload rows with D > 0
itl, stall = collections.defaultdict(list), collections.defaultdict(list)
for p in glob.glob(f"{R}/matrix/s*/*/dl_*/*.csv"):
    cell = p.split("/")[-3]
    for r in csv.DictReader(open(p)):
        key = (cell, r["n"], r["new"])
        if os.path.basename(p).startswith("itl_"): itl[key].append((float(r["itl_p50"]), float(r["itl_p99"])))
        elif r["D"] != "0" and r["stall_ms"]: stall[key].append(float(r["stall_ms"]))
with open(f"{R}/decoders_d4.csv", "w") as f:
    w = csv.writer(f); w.writerow(["cell", "n", "new", "itl_p50_ms", "itl_p99_ms", "stall_median_ms", "stall_max_ms", "reloads"])
    for k in sorted(itl):
        s = stall.get(k, [])
        w.writerow([*k, med([a for a, _ in itl[k]]), med([b for _, b in itl[k]]), med(s), max(s) if s else "", len(s)])

# B. KV-Bench rows: warm (cold prefill), hit (prefix on GPU), probe (prefix evicted to CPU tier, then reloaded; off: recomputed)
kv = collections.defaultdict(list)
for p in glob.glob(f"{R}/matrix/s*/*/kvbench/kvbench.csv"):
    cell = p.split("/")[-3]
    for r in csv.DictReader(open(p)):
        if r["ok"] == "1": kv[(cell, int(r["n"]), r["phase"])].append(float(r["ttft_ms"]))
with open(f"{R}/kvbench_probe.csv", "w") as f:
    w = csv.writer(f); w.writerow(["cell", "n", "warm_ms", "hit_ms", "probe_ms", "probes"])
    for cell, n in sorted({(c, n) for c, n, _ in kv}):
        w.writerow([cell, n, med(kv[(cell, n, "warm")]), med(kv[(cell, n, "hit")]), med(kv[(cell, n, "probe")]), len(kv[(cell, n, "probe")])])
print("wrote decoders_d4.csv, kvbench_probe.csv")
