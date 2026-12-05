"""Per-label TTFT (client first body byte - send) median / p90 / p99 / max, and mean GPU power + mean SM clock per phase.
  python optimizations/1_clock_floor/ttft_summary.py RUN_DIR      (needs client.csv, optional phases.txt "label t_start t_end" epoch s, clocks.csv)"""
import csv, datetime as dt, os, statistics as st, sys
d = sys.argv[1]; by = {}
for r in csv.DictReader(open(os.path.join(d, "client.csv"))):
    by.setdefault(r["label"], []).append((int(r["t_first_ns"]) - int(r["t_send_ns"])) / 1e6)
ph = {}
if os.path.exists(os.path.join(d, "phases.txt")):
    for l in open(os.path.join(d, "phases.txt")):
        n, a, b = l.split(); ph[n] = (float(a), float(b))
clk = []
if os.path.exists(os.path.join(d, "clocks.csv")):
    for r in csv.reader(open(os.path.join(d, "clocks.csv"))):
        try:
            t = dt.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
            clk.append((t, int(r[1].split()[0]), float(r[3].split()[0])))
        except Exception: pass
for n, v in by.items():
    v = sorted(v); q = lambda p: v[min(len(v) - 1, int(p * len(v)))]
    s = f"{n:12s} n={len(v):3d} p50 {st.median(v):7.2f}  p90 {q(.9):7.2f}  p99 {q(.99):7.2f}  max {v[-1]:7.2f} ms"
    if n in ph and clk:
        w = [(c, p) for t, c, p in clk if ph[n][0] <= t <= ph[n][1]]
        if w: s += f" | power {st.mean(p for c, p in w):5.1f} W, SM {st.mean(c for c, p in w):6.0f} MHz"
    print(s)
