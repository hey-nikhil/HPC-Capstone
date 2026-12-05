# Hybrid reload: standalone prediction, from primitives measured BEFORE any hybrid run:
#   R(m): recompute of m tokens (results/mha/hybrid/primitives.csv), L(k) = copy of k tokens (pipeline test, copy_only), C(n,new) (pipeline test, compute_only).
#   T(m) = max(R(m) + C, L(n-m) + C/24) for 0 < m < n ; T(0) = max(L(n), C) + min(L(n), C)/24 (the pipeline) ; T(n) = R(n) + C.
import csv, statistics as st, collections
Rm = collections.defaultdict(list)
for r in csv.DictReader(open("results/mha/hybrid/primitives.csv")): Rm[int(r["m"])].append(float(r["R_ms"]))
ms_ = sorted(Rm); R_pts = [(m, st.median(Rm[m])) for m in ms_ if m >= 256]
slope, icpt = st.linear_regression([p[0] for p in R_pts], [p[1] for p in R_pts])
R = lambda m: 0.0 if m == 0 else icpt + slope * m
B = collections.defaultdict(list)
for r in csv.DictReader(open("results/mha/pipeline/pipeline.csv")): B[(int(r["n"]), int(r["new"]), r["mode"])].append(float(r["ms"]))
Lk = {n: st.median(B[(n, 64, "copy_only")]) for n in (512, 1024, 2048, 3072)}
lslope = Lk[3072] / 3072
Lf = lambda k: lslope * k
rows = []
FR = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0]
print("R(m) = %.2f + %.4f ms * m (m >= 256 fit); L(k) = %.5f ms * k" % (icpt, slope, lslope))
for n, new in [(1024, 64), (1024, 170), (2048, 64), (2048, 170), (3072, 64), (3072, 170), (3072, 512)]:
    C = st.median(B[(n, new, "compute_only")])
    T = lambda m: (max(Lf(n), C) + min(Lf(n), C) / 24) if m == 0 else (R(n) + C if m == n else max(R(m) + C, Lf(n - m) + C / 24))
    grid = sorted({0 if f == 0 else n if f == 1.0 else max(16, round(f * n / 16) * 16) for f in FR})
    best_m = min(grid, key=T)
    mstar = max(0.0, (Lf(n) - C * (1 - 1 / 24)) / (slope + lslope)) if C < Lf(n) else 0.0
    pure = min(T(0), T(n))
    rows.append(dict(n=n, new=new, C_ms=round(C, 2), pipelined_T0_ms=round(T(0), 2), recompute_Tn_ms=round(T(n), 2), m_star=round(mstar), best_grid_m=best_m,
                     hybrid_T_at_best_grid_ms=round(T(best_m), 2), predicted_gain_vs_best_pure=round(pure / T(best_m), 3),
                     **{f"T(m={m})": round(T(m), 1) for m in grid}))
    print({k: v for k, v in rows[-1].items()})
keys = sorted({k for r in rows for k in r}, key=lambda k: (not k[0].islower() or k.startswith("T("), k))
with open("results/mha/predictions/p_hybrid_standalone.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys, restval=""); w.writeheader(); w.writerows(rows)