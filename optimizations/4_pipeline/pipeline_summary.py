# Per-layer pipeline: predicted vs measured. P = max(L,C) + min(L,C)/24 (+-15%); S = serial - P in [0.75, 1.0] x min(L,C).
import csv, statistics as st, collections, json
d = collections.defaultdict(list)
for r in csv.DictReader(open("results/mha/pipeline/pipeline.csv")):
    d[(int(r["n"]), int(r["new"]), r["mode"], int(r["group"]))].append(float(r["ms"]))
med = lambda k: st.median(d[k])
rows = []
for n in (512, 1024, 2048, 3072):
    for new in (64, 170, 512):
        L, C = med((n, new, "copy_only", 0)) if (n, new, "copy_only", 0) in d else med((n, new, "copy_only", 0)), med((n, new, "compute_only", 0))
        ser, p1, p4 = med((n, new, "serial", 0)), med((n, new, "pipelined", 1)), med((n, new, "pipelined", 4))
        pred = max(L, C) + min(L, C) / 24
        S = ser - p1
        rows.append(dict(n=n, new=new, L_ms=round(L, 2), C_ms=round(C, 2), serial_ms=round(ser, 2), pipelined_g1_ms=round(p1, 2), pipelined_g4_ms=round(p4, 2),
                         predicted_P_ms=round(pred, 2), P_error_pct=round(100 * (p1 - pred) / pred, 1), saving_ms=round(S, 2), saving_over_min_LC=round(S / min(L, C), 2),
                         speedup=round(ser / p1, 2)))
w = csv.DictWriter(open("results/mha/pipeline/pipeline_vs_prediction.csv", "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(*r.values(), sep="\t")
print("max |P error| %:", max(abs(r["P_error_pct"]) for r in rows), " saving/min(L,C) range:", min(r["saving_over_min_LC"] for r in rows), max(r["saving_over_min_LC"] for r in rows))