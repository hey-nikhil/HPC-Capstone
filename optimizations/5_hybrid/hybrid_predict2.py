# Hybrid reload, second prediction (after seeing that R(m) is a staircase in m): prediction for tile-aligned m, from measured primitives only.
#   T(m) = OFFSET + max(R(m) + C, L(n-m) + C/24); T(0) = OFFSET + max(L,C) + min(L,C)/24.   OFFSET = 1.7 ms (host enqueue of the 48 copies, seen in the pipeline test and in the overlap probe).
import csv, statistics as st, collections
R = collections.defaultdict(list)
for f in ("primitives.csv", "primitives_fine.csv"):
    for r in csv.DictReader(open("results/mha/hybrid/" + f)): R[int(r["m"])].append(float(r["R_ms"]))
Rmed = {m: st.median(v) for m, v in R.items()}
B = collections.defaultdict(list)
for r in csv.DictReader(open("results/mha/pipeline/pipeline.csv")): B[(int(r["n"]), int(r["new"]), r["mode"])].append(float(r["ms"]))
lsl = st.median(B[(3072, 64, "copy_only")]) / 3072
OFF = 1.7; ALIGNED = [128, 256, 384, 512, 768]
rows = []
for n, new in [(2048, 64), (2048, 170), (3072, 64), (3072, 170)]:
    C = st.median(B[(n, new, "compute_only")]); L = lsl * n
    T = lambda m: OFF + ((max(L, C) + min(L, C) / 24) if m == 0 else max(Rmed[m] + C, lsl * (n - m) + C / 24))
    ms = [0] + [m for m in ALIGNED if m < n]; best = min(ms, key=T)
    rows.append(dict(n=n, new=new, best_m=best, T0=round(T(0), 2), T_best=round(T(best), 2), gain=round(T(0) / T(best), 3), **{f"T(m={m})": round(T(m), 1) for m in ms}))
    print(rows[-1])
keys = ["n", "new", "best_m", "T0", "T_best", "gain"] + [f"T(m={m})" for m in [0] + ALIGNED]
w = csv.DictWriter(open("results/mha/predictions/p_hybrid_aligned.csv", "w", newline=""), fieldnames=keys, restval=""); w.writeheader(); w.writerows(rows)