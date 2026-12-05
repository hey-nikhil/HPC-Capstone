#!/usr/bin/env python3
"""Builds the tables for the report from the pulled results. Prints markdown; nothing is typed by hand."""
import csv, glob, os, re, sys, statistics as st, collections
R = sys.argv[1] if len(sys.argv) > 1 else "results/pp"   # folder box_run.sh wrote (default results/pp)
def rd(p): return list(csv.DictReader(open(f"{R}/{p}")))
S = rd("summary.csv")
print("summary columns:", list(S[0].keys()), "rows", len(S)); print("ok counts:", collections.Counter((r["ok"], r["not_ok"]) for r in S))
print("session_medians sample:", S[0]["session_medians"], S[40]["session_medians"])
M = {(r["cell"], int(r["n"]), int(r["new"]), int(r["D"])): r for r in S}
f = lambda r, k="ttft_median": float(r[k])

print("\n### A. predictions vs measured (D = 0, median ms)")
print("| model | PP | n | new | mode | predicted | measured | error | min-max |\n|---|---|---|---|---|---|---|---|---|")
errs = collections.defaultdict(list)
for tag, pf in (("q7", "predictions_q7.csv"), ("q14", "predictions_q14.csv")):
    for p in rd(pf):
        N, n, new = int(p["N"]), int(p["n"]), int(p["new"])
        for mode in ("native", "sync", "lw"):
            r = M.get((f"{tag}_{mode}_pp{N}", n, new, 0))
            if not r: continue
            pred, meas = float(p[mode]), f(r); e = (meas - pred) / pred * 100; errs[(tag, mode)].append(abs(e))
            print(f"| {tag} | {N} | {n} | {new} | {mode} | {pred:.1f} | {meas:.1f} | {e:+.0f}% | {f(r,'ttft_min'):.0f}-{f(r,'ttft_max'):.0f} |")
print("\nmean absolute error by model/mode:", {k: round(st.mean(v)) for k, v in errs.items()})
print("hit_ms/C_ms used (q7 N=4):", [(p["n"], p["new"], p["hit_ms"], p["C_ms"], p["B_gb_s"], p["L_ms"]) for p in rd("predictions_q7.csv") if p["N"] == "4"][:3])

print("\n### B. reload vs recompute (D = 0)")
print("| model | PP | n:new | off ms | native ms | speed-up | lw ms | lw vs native |\n|---|---|---|---|---|---|---|---|")
for tag, N in (("q7", 2), ("q7", 4), ("q14", 4)):
    for n, new in ((1024, 64), (4096, 64), (4096, 600), (8192, 64), (8192, 600)):
        o, na, lw = (M.get((f"{tag}_{m}_pp{N}", n, new, 0)) for m in ("off", "native", "lw"))
        if o and na and lw: print(f"| {tag} | {N} | {n}:{new} | {f(o):.0f} | {f(na):.0f} | {f(o)/f(na):.1f}x | {f(lw):.0f} | {f(na)/f(lw):.2f}x |")

print("\n### C. all cells, median TTFT ms at D=0 (and D=4 where run)")
pts = [(1024, 64, 0), (4096, 64, 0), (4096, 600, 0), (4096, 600, 4), (8192, 64, 0), (8192, 64, 4), (8192, 600, 0)]
print("| cell | " + " | ".join(f"{n}:{w} D{d}" for n, w, d in pts) + " |\n|---|" + "---|" * len(pts))
for c in sorted({r["cell"] for r in S}):
    print(f"| {c} | " + " | ".join(f"{f(M[(c,n,w,d)]):.0f}" if (c, n, w, d) in M else "-" for n, w, d in pts) + " |")

print("\n### D. PP scaling at 8192:64 D=0 (native / sync / lw / stock)")
for tag in ("q7",):
    for m in ("native", "sync", "lw", "stock", "off"):
        print(m, {N: round(f(M[(f"{tag}_{m}_pp{N}", 8192, 64, 0)])) for N in (2, 4) if (f"{tag}_{m}_pp{N}", 8192, 64, 0) in M})
print("tp4 native:", round(f(M[("q7_native_tp4", 8192, 64, 0)])))

print("\n### E. decode stall effect: native D=4 minus D=0 (8192:64 and 4096:600)")
for c in sorted({r["cell"] for r in S}):
    a = [(f(M[(c, 8192, 64, 4)]) - f(M[(c, 8192, 64, 0)])) if (c, 8192, 64, 4) in M else None, (f(M[(c, 4096, 600, 4)]) - f(M[(c, 4096, 600, 0)])) if (c, 4096, 600, 4) in M else None]
    print(c, [round(x) if x is not None else None for x in a])

print("\n### F. exactness")
X = rd("exact_compare_q7.csv") + rd("exact_compare_q14.csv")
g = collections.defaultdict(list)
for r in X: g[(r["ref"], r["file"].split("/")[1] if "/" in r["file"] else r["file"], r["file"].split("/")[0])].append(r)
print("| ref | file | session | prompts equal | max logprob diff |\n|---|---|---|---|---|")
for (ref, fl, ses), rows in sorted(g.items()):
    print(f"| {ref.split('/')[-1]} | {fl} | {ses} | {sum(int(x['tokens_equal']) for x in rows)}/{len(rows)} | {max(float(x['max_lp_diff']) for x in rows):.3f} |")

print("\n### G. traces (big reloads, bytes > 1 GB)")
print("| trace | reloads | per-GPU copy ms (median) | per-GPU GB/s (median) | wall ms | all-GPU overlap | start offsets ms (max) |\n|---|---|---|---|---|---|---|")
for p in sorted(glob.glob(f"{R}/traces/*.csv")):
    T = list(csv.DictReader(open(p))); big = [r for r in T if int(r["bytes"]) > 1e9]; gpus = sorted({int(r["gpu"]) for r in big})
    cm = {g_: st.median(float(r["copy_ms"]) for r in big if int(r["gpu"]) == g_) for g_ in gpus}; gb = {g_: st.median(float(r["gb_s"]) for r in big if int(r["gpu"]) == g_) for g_ in gpus}
    wall = st.median({r["reload"]: float(r["wall_ms"]) for r in big}.values()); ov = st.median({r["reload"]: float(r["all_gpus_overlap"]) for r in big}.values())
    so = max(float(r["start_offset_ms"]) for r in big); kw = max(float(r["kernel_in_window_ms"]) for r in big)
    print(f"| {os.path.basename(p)[:-4]} | {len({r['reload'] for r in big})} | " + ", ".join(f"g{k}:{v:.0f}" for k, v in cm.items()) + " | " + ", ".join(f"g{k}:{v:.1f}" for k, v in gb.items()) + f" | {wall:.0f} | {ov:.2f} | {so:.2f} (kernel in window max {kw:.3f}) |")
    sm = [r for r in T if int(r["bytes"]) < 1e8]
    if sm:
        offs = collections.defaultdict(list)
        for r in sm: offs[int(r["gpu"])].append(float(r["start_offset_ms"]))
        print(f"|  small (prime) loads {int(sm[0]['bytes'])/1e6:.0f} MB per GPU | {len({r['reload'] for r in sm})} | | | median wall {st.median({r['reload']: float(r['wall_ms']) for r in sm}.values()):.1f} | | median start offset by GPU: " + ", ".join(f"g{k}:{st.median(v):.1f}" for k, v in sorted(offs.items())) + " |")

print("\n### H. timing")
T = list(csv.reader(open(f"{R}/logs/timing.csv")))
smoke = [r for r in T if r[1] == "0"]; m1 = [r for r in T if r[1] == "1"]; m2 = [r for r in T if r[1] == "2"]
print("smoke rows", len(smoke), "s1 cells", len(m1), "sum min", round(sum(int(r[2]) for r in m1) / 60), "median s", st.median(int(r[2]) for r in m1), "| s2 cells", len(m2), "sum min", round(sum(int(r[2]) for r in m2) / 60), "median s", st.median(int(r[2]) for r in m2))
print("failed rc:", [r for r in T if r[3] != "0"])
print("per-cell times s1:", {r[0]: int(r[2]) for r in m1})

print("\n### I. Copy bandwidth with several GPUs at once (mean per-GPU GB/s over trials, aggregate = total bytes / wall)")
G = rd("multi_gpu_copy/multi.csv"); grp = collections.defaultdict(list)
for r in G: grp[(r["label"], r["gpus"], r["dir"], r["gpu"])].append(float(r["gb_s"]))
agg = collections.defaultdict(list)
for r in G: agg[(r["label"])].append((float(r["agg_gb_s"]), float(r["overlap"])))
for lab in dict.fromkeys(r["label"] for r in G):
    per = {k[3]: round(st.mean(v), 1) for k, v in grp.items() if k[0] == lab}
    print(lab, "per GPU", per, "agg", round(st.mean(a for a, _ in agg[lab]), 1), "overlap", round(st.mean(o for _, o in agg[lab]), 2))

print("\n### J. canary clocks")
try:
    C = rd("logs/canary.csv"); print(list(C[0].keys())); print(len(C), "rows")
    for k in list(C[0].keys())[1:4]:
        try: v = [float(r[k]) for r in C]; print(k, "min", min(v), "median", st.median(v), "max", max(v))
        except Exception: pass
except Exception as e: print("canary:", e)

print("\n### K. kvbench output present:", sorted(glob.glob(f"{R}/matrix/s1/*/kvbench*"))[:3], len(glob.glob(f"{R}/matrix/s1/*/kvbench")))
