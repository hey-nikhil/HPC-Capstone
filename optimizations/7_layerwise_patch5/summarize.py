# Layer-wise reload under load, summary: per k/new/D/mode, medians over sessions. A burst = k reloads in one go (rows i in groups of k within a round).
import csv, glob, statistics as st
from collections import defaultdict
R = defaultdict(lambda: defaultdict(list)); I = defaultdict(list); tot = ok = 0
for f in glob.glob("results/mha/layerwise_bursts/k*/*_s*.csv"):
    bursts = defaultdict(list)
    for r in csv.DictReader(open(f)):
        key = (int(r["k"]), int(r["new"]), int(r["D"]), r["mode"])
        if "itl_p50" in r: I[key].append((float(r["itl_p50"]), float(r["itl_p99"]))); continue
        tot += 1; ok += int(r["ok"]); bursts[key, r["session"], r["rnd"], int(r["i"]) // int(r["k"])].append(r)
    for (key, s, _, _), b in bursts.items():
        t = [float(x["ttft_ms"]) for x in b]
        R[key]["mean", s].append(st.mean(t)); R[key]["last", s].append(max(t)); R[key]["first", s].append(min(t))
        if b[0]["stall_ms"]: R[key]["stall", s].append(max(float(x["stall_ms"]) for x in b))
print("rows", tot, "ok", ok); out = []
for key in sorted(R, key=lambda k: (k[1], k[2], k[0], ["native", "sync", "lw"].index(k[3]))):
    o = dict(k=key[0], new=key[1], D=key[2], mode=key[3])
    for c in ("mean", "first", "last", "stall"):
        m = [st.median(v) for (q, _), v in R[key].items() if q == c]
        o[c] = round(st.median(m), 1) if m else ""; o[c + "_min"] = round(min(m), 1) if m else ""; o[c + "_max"] = round(max(m), 1) if m else ""
    o["itl_p50"] = round(st.median([x[0] for x in I[key]]), 2) if I[key] else ""; out.append(o)
with open("results/mha/layerwise_bursts/summary.csv", "w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
for o in out: print(f"new={o['new']} D={o['D']} K={o['k']} {o['mode']:6s} mean={o['mean']} [{o['mean_min']}-{o['mean_max']}] first={o['first']} last={o['last']} [{o['last_min']}-{o['last_max']}] stall={o['stall']} itl={o['itl_p50']}")
