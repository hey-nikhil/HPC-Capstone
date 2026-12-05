# Hybrid reload: measured vs the frozen standalone prediction; also a post-hoc fix of R(m) (floor at small m) clearly labelled.
import csv, json, statistics as st, collections
M = collections.defaultdict(list)
for r in csv.DictReader(open("results/mha/hybrid/hybrid.csv")): M[(int(r["n"]), int(r["new"]), int(r["m"]))].append(float(r["ms"]))
P = {}
for r in csv.DictReader(open("results/mha/predictions/p_hybrid_standalone.csv")):
    for k, v in r.items():
        if k.startswith("T(m=") and v != "": P[(int(r["n"]), int(r["new"]), int(k[4:-1]))] = float(v)
PRED = {(int(r["n"]), int(r["new"])): r for r in csv.DictReader(open("results/mha/predictions/p_hybrid_standalone.csv"))}
chk = json.load(open("results/mha/hybrid/hybrid.json"))["checks"]
Rm = collections.defaultdict(list)
for r in csv.DictReader(open("results/mha/hybrid/primitives.csv")): Rm[int(r["m"])].append(float(r["R_ms"]))
slope = 0.0748; floor = st.median(Rm[64])
R2 = lambda m: 0.0 if m == 0 else max(floor, -0.92 + slope * m)       # post-hoc: weight-streaming floor of one pass
B = collections.defaultdict(list)
for r in csv.DictReader(open("results/mha/pipeline/pipeline.csv")): B[(int(r["n"]), int(r["new"]), r["mode"])].append(float(r["ms"]))
lsl = st.median(B[(3072, 64, "copy_only")]) / 3072
print("n new | best m (pred) | measured best gain (pred) | max curve error vs frozen model | max error post-hoc floor model")
rows = []
for (n, new) in sorted({(k[0], k[1]) for k in M}):
    ms = sorted(k[2] for k in M if k[:2] == (n, new)); med = {m: st.median(M[(n, new, m)]) for m in ms}
    best = min(ms, key=med.get); gain = med[0] / med[best]
    errs = {m: 100 * (med[m] - P[(n, new, m)]) / P[(n, new, m)] for m in ms}
    C = st.median(B[(n, new, "compute_only")])
    T2 = lambda m: (max(lsl * n, C) + min(lsl * n, C) / 24) if m == 0 else (R2(n) + C if m == n else max(R2(m) + C, lsl * (n - m) + C / 24))
    errs2 = {m: 100 * (med[m] - T2(m)) / T2(m) for m in ms}
    pr = PRED[(n, new)]
    rows.append(dict(n=n, new=new, best_m=best, pred_best_m=int(pr["best_grid_m"]), gain=round(gain, 3), pred_gain=float(pr["predicted_gain_vs_best_pure"]),
                     max_err_pct=round(max(errs.values(), key=abs), 1), max_err_posthoc_pct=round(max(errs2.values(), key=abs), 1),
                     T0=round(med[0], 2), T_best=round(med[best], 2)))
    print(*rows[-1].values(), sep="\t")
c = [x for x in chk]
print("argmax_equal all:", all(x["argmax_equal"] for x in c), " max logit diff:", max(x["maxdiff_vs_load_all"] for x in c), " points:", len(c))
w = csv.DictWriter(open("results/mha/hybrid/hybrid_vs_prediction.csv", "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)