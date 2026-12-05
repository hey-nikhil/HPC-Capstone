import csv, json, statistics as st, collections
M = collections.defaultdict(list)
for r in csv.DictReader(open("results/mha/hybrid/hybrid_aligned.csv")): M[(int(r["n"]), int(r["new"]), int(r["m"]))].append(float(r["ms"]))
P = {}; PB = {}
for r in csv.DictReader(open("results/mha/predictions/p_hybrid_aligned.csv")):
    PB[(int(r["n"]), int(r["new"]))] = (int(r["best_m"]), float(r["gain"]))
    for k, v in r.items():
        if k.startswith("T(m=") and v != "": P[(int(r["n"]), int(r["new"]), int(k[4:-1]))] = float(v)
rows = []
for (n, new) in sorted(PB):
    ms = sorted(k[2] for k in M if k[:2] == (n, new)); med = {m: st.median(M[(n, new, m)]) for m in ms}; mn = {m: min(M[(n, new, m)]) for m in ms}
    best = min(ms, key=med.get)
    errs = {m: round(100 * (med[m] - P[(n, new, m)]) / P[(n, new, m)], 1) for m in ms}
    errmin = {m: round(100 * (mn[m] - P[(n, new, m)]) / P[(n, new, m)], 1) for m in ms}
    rows.append(dict(n=n, new=new, pred_best_m=PB[(n, new)][0], best_m=best, pred_gain=PB[(n, new)][1], gain=round(med[0] / med[best], 3),
                     worst_err_median_pct=max(errs.values(), key=abs), worst_err_min_pct=max(errmin.values(), key=abs), T0=round(med[0], 1), T_best=round(med[best], 1)))
    print(rows[-1]); print("   err% of median per m:", errs, " of min:", errmin)
chk = json.load(open("results/mha/hybrid/hybrid_aligned.json"))["checks"]
print("argmax_equal all:", all(c["argmax_equal"] for c in chk), "max logit diff:", max(c["maxdiff_vs_load_all"] for c in chk), "runs:", len(chk))
w = csv.DictWriter(open("results/mha/hybrid/hybrid_aligned_vs_prediction.csv", "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)