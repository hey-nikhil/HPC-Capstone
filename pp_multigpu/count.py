import csv, collections, sys
R = sys.argv[1] if len(sys.argv) > 1 else "results/pp"   # folder box_run.sh wrote (default results/pp)
S = {(r["cell"], int(r["n"]), int(r["new"]), int(r["D"])): float(r["ttft_median"]) for r in csv.DictReader(open(f"{R}/summary.csv"))}
c = collections.defaultdict(lambda: [0, 0, 0, 0])   # within15, total, over(+), under(-)
for tag, pf in (("q7", "predictions_q7.csv"), ("q14", "predictions_q14.csv")):
    for p in csv.DictReader(open(f"{R}/{pf}")):
        for m in ("native", "sync", "lw"):
            k = (f"{tag}_{m}_pp{p['N']}", int(p["n"]), int(p["new"]), 0)
            if k not in S: continue
            e = (S[k] - float(p[m])) / float(p[m]) * 100
            c[m][1] += 1; c[m][0] += abs(e) <= 15; c[m][2] += e > 15; c[m][3] += e < -15
for m, v in c.items(): print(m, "within +-15%:", v[0], "of", v[1], "| measured more than 15% above prediction:", v[2], "| more than 15% below:", v[3])
tot = sum(v[1] for v in c.values()); print("all", sum(v[0] for v in c.values()), "of", tot)
# residual of native TTFT over (hit_ms + slowest GPU copy time) at D=0, q7
import statistics as st
for N, rate in ((2, 23.6), (4, 12.5)):
    for p in csv.DictReader(open(f"{R}/predictions_q7.csv")):
        if int(p["N"]) != N or p["new"] != "64": continue
        n = int(p["n"]); bytes_gpu = n * 524288 / N; copy = bytes_gpu / rate / 1e6
        meas = S[(f"q7_native_pp{N}", n, 64, 0)]
        print(f"PP{N} n={n}: hit {float(p['hit_ms']):.1f} + copy at slowest rate {copy:.1f} = {float(p['hit_ms'])+copy:.1f}; measured {meas:.1f}; residual {meas-float(p['hit_ms'])-copy:+.1f} ms")
