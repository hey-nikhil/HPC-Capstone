#!/usr/bin/env python3
"""plots.py: figures from results/ CSVs only (no numbers typed in). Each figure is its own function.

    python analysis/plots.py all                 # writes figures/<tag>/<name>.png + the plotted points as <name>.csv

Names: roofline, breakeven_predicted, pcie_blocks, openmp_scaling, load_curve, prefix_sharing, cache_pressure, breakeven_measured,
isolation_and_tier, clock_timeline.
Colours: categorical slots 1-4 of the dataviz reference palette (validated for colour-vision deficiency); slots 3 and 4
are below 3:1 contrast, so every series also gets a marker shape and a direct label.
"""
import argparse, csv, json, os, statistics as st
import matplotlib
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../config"))   # config/
from config import CFG, MODEL, path as cfg_path
from predict import kv_bytes_per_token
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]          # blue, orange, aqua, yellow (fixed order)
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
F, EXP = CFG["folders"], CFG["experiments"]
SERVING = f"{F['serving']}/rep0"    # serving without offload, run 0
T0S = [str(float(t)) for t in CFG["predict"]["T0_ms"]]


def pool(a):                             # measured KV pool (tokens), first line of pool.txt
    return int(open(f"results/{a.tag}/pool.txt").read().split("tokens")[0].split(":")[1].replace(",", ""))


def kv_kib():
    return kv_bytes_per_token(json.load(open(cfg_path(CFG["model"]["config"])))) // 1024


label = lambda a: CFG["model"]["name"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.6, "lines.markersize": 5,
                     "legend.frameon": False, "figure.dpi": 150})


def med(path, keys, val, keep=lambda r: True):
    """{key tuple: (median, min, max)} over trials."""
    d = {}
    for r in csv.DictReader(l for l in open(path) if not l.startswith("#")):
        if keep(r): d.setdefault(tuple(r[k] for k in keys), []).append(float(r[val]))
    return {k: (st.median(v), min(v), max(v)) for k, v in d.items()}


def save(fig, rows, name, a):
    out = f"figures/{a.tag}"; os.makedirs(out, exist_ok=True)
    fig.savefig(f"{out}/{name}.png", bbox_inches="tight"); plt.close(fig)
    with open(f"{out}/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", f"{out}/{name}.png")


def roofline(a):
    """Roofline: attainable GFLOP/s = min(GEMM peak, AI x read bandwidth), both measured (ceilings.csv)."""
    R = f"results/{a.tag}"
    ceil = list(csv.DictReader(open(f"{R}/ceilings.csv")))
    bw = st.median(float(r["read_gb_s"]) for r in ceil); peak = st.median(float(r["matmul_fp16_tflops"]) for r in ceil) * 1e3
    pre = med(f"{R}/{F['prefill_decode']}/prefill_graph.csv", ["n"], "gflop_s")
    ai_pre = med(f"{R}/{F['prefill_decode']}/prefill_graph.csv", ["n"], "ai_flop_per_byte")
    ok = lambda r: r["trial"] != "OOM" and r.get("spilled") == "False"
    dec = med(f"{R}/{F['prefill_decode']}/decode_graph.csv", ["context", "batch"], "gflop_s", ok)
    ai_dec = med(f"{R}/{F['prefill_decode']}/decode_graph.csv", ["context", "batch"], "ai_flop_per_byte", ok)
    fig, ax = plt.subplots(figsize=(6.4, 4))
    xs = [0.5, peak / bw, 5000]                               # the knee (ridge point) is peak / bw FLOP/byte
    ax.plot(xs, [min(peak, x * bw) for x in xs], color=MUTED, lw=1)
    ax.text(0.55, 0.55 * bw * 1.6, f"read {bw:.0f} GB/s", color=MUTED, rotation=31)
    ax.annotate(f"ridge {peak / bw:.0f} FLOP/B", (peak / bw, peak), textcoords="offset points", xytext=(-30, -14), color=MUTED, fontsize=8)
    ax.text(900, peak * 1.12, f"fp16 GEMM {peak / 1e3:.1f} TFLOP/s", color=MUTED)
    rows = []
    series = [("prefill, batch 1", sorted(pre, key=lambda k: int(k[0])), pre, ai_pre, "o", 0, lambda k: f"n={k[0]}", (5, -10)),
              ("decode, context 512", sorted((k for k in dec if k[0] == "512"), key=lambda k: int(k[1])), dec, ai_dec, "s", 1, lambda k: f"b={k[1]}", (-24, 4)),
              ("decode, context 2048", sorted((k for k in dec if k[0] == "2048"), key=lambda k: int(k[1])), dec, ai_dec, "^", 2, lambda k: f"b={k[1]}", (6, -10))]
    for name, ks, perf, ai, mk, ci, lab, off in series:
        x = [ai[k][0] for k in ks]; y = [perf[k][0] for k in ks]
        ax.plot(x, y, marker=mk, color=C[ci], label=name)
        ends = ((ks[-1], x[-1], y[-1]),) if name == "decode, context 512" else ((ks[0], x[0], y[0]), (ks[-1], x[-1], y[-1]))
        for k, xi, yi in ends:                                  # b=1 is at the same point for both contexts: label once
            ax.annotate(lab(k), (xi, yi), textcoords="offset points", xytext=off, color=INK, fontsize=8)
        rows += [dict(series=name, point=lab(k), ai_flop_per_byte=xi, gflop_s=yi) for k, xi, yi in zip(ks, x, y)]
    ax.set(xscale="log", yscale="log", xlabel="arithmetic intensity (FLOP / byte)", ylabel="achieved GFLOP/s",
           title=f"Roofline, RTX 3050 Laptop (measured ceilings), {label(a)}")
    ax.legend(loc="lower right")
    save(fig, rows, "roofline", a)


def breakeven_predicted(a):
    """Measured recompute vs predicted reload (T0 + n*s/B) for T0 = 1, 5, 20 ms; n* marked where it falls in range."""
    rows = list(csv.DictReader(open(f"results/{a.tag}/predictions/breakeven.csv")))
    fig, ax = plt.subplots(figsize=(6.4, 4))
    rec = [(int(r["n"]), float(r["recompute_ms_measured"])) for r in rows if r["T0_ms"] == T0S[0]]
    ax.plot(*zip(*rec), marker="o", color=C[0], label="recompute (measured, CUDA graph)")
    ax.annotate("recompute", rec[-1], textcoords="offset points", xytext=(6, -3), color=INK)
    for ci, (T0, mk, dy) in enumerate(zip(T0S, "s^D", (-9, 0, 6)), start=1):
        pts = [(int(r["n"]), float(r["reload_ms_predicted"])) for r in rows if r["T0_ms"] == T0]
        ax.plot(*zip(*pts), marker=mk, color=C[ci], ls="--", label=f"reload, T0 = {float(T0):.0f} ms (predicted)")
        ax.annotate(f"reload T0={float(T0):.0f}", pts[-1], textcoords="offset points", xytext=(6, dy), color=INK, fontsize=8)
        ns = next(r["n_star_curve"] for r in rows if r["T0_ms"] == T0)
        if not ns.startswith("<"):
            ax.axvline(float(ns), color=C[ci], lw=1, ls=":")
            ax.annotate(f"n* = {float(ns):.0f}", (float(ns), 4), textcoords="offset points", xytext=(4, 0), color=INK)
    ax.set(xscale="log", yscale="log", xlabel="prefix length n (tokens)", ylabel="time to restore the prefix KV (ms)",
           title=f"Predicted break-even, {label(a)} (B = {CFG['predict']['B_gb_s']} GB/s pinned, s = {kv_kib()} KiB/token)")
    ax.set_xscale("log", base=2); ax.set_xlim(100, 9000)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, rows, "breakeven_predicted", a)


def pcie_blocks(a):
    """(a) host->device and device->host copy bandwidth vs size; (b) the same 256 MiB moved as blocks."""
    R = f"results/{a.tag}"
    sw = med(f"{R}/{F['pcie']}/sweep_idle.csv", ["memory", "direction", "bytes"], "gb_s")
    bg = med(f"{R}/{F['block_gather']}/block_gather_idle.csv", ["variant", "block_bytes"], "gb_s")
    fig, (p, q) = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    rows = []
    for ci, (mem, dirn, mk) in enumerate((("pinned", "H2D", "o"), ("pageable", "H2D", "s"), ("pinned", "D2H", "^"), ("pageable", "D2H", "D"))):
        ks = sorted((k for k in sw if k[0] == mem and k[1] == dirn), key=lambda k: int(k[2]))
        x = [int(k[2]) for k in ks]; y = [sw[k][0] for k in ks]
        p.plot(x, y, marker=mk, color=C[ci], label=f"{mem} {dirn}", ms=3.5)
        p.fill_between(x, [sw[k][1] for k in ks], [sw[k][2] for k in ks], color=C[ci], alpha=0.15, lw=0)
        rows += [dict(panel="a", series=f"{mem} {dirn}", bytes=xi, gb_s_median=sw[k][0], gb_s_min=sw[k][1], gb_s_max=sw[k][2]) for k, xi in zip(ks, x)]
    p.set(xscale="log", xlabel="copy size (bytes)", ylabel="GB/s (median, band = min-max of 5 trials)", title="(a) one copy, by size")
    p.set_xscale("log", base=2); p.legend(loc="upper left", fontsize=8)
    for ci, (v, mk, lab) in enumerate((("direct", "o", "one async copy per block"), ("staged", "s", "CPU gather, then one copy"))):
        ks = sorted((k for k in bg if k[0] == v), key=lambda k: int(k[1]))
        x = [int(k[1]) for k in ks]; y = [bg[k][0] for k in ks]
        q.plot(x, y, marker=mk, color=C[ci], label=lab)
        rows += [dict(panel="b", series=v, bytes=xi, gb_s_median=bg[k][0], gb_s_min=bg[k][1], gb_s_max=bg[k][2]) for k, xi in zip(ks, x)]
    one = next(v for k, v in bg.items() if k[0] == "one")[0]
    q.axhline(one, color=MUTED, lw=1); q.annotate(f"one 256 MiB copy {one:.2f}", (4096, one), textcoords="offset points", xytext=(0, 4), color=MUTED)
    for b, lab in ((196608, "GQA 16 tok"), (1572864, "MHA 16 tok")):
        if b <= max(int(k[1]) for k in bg):
            q.axvline(b, color=GRID, lw=1); q.annotate(lab, (b, 3.6), rotation=90, textcoords="offset points", xytext=(-9, 0), color=MUTED, fontsize=7)
    q.set(xscale="log", xlabel="block size (bytes)", title="(b) 256 MiB moved as blocks")
    q.set_xscale("log", base=2); q.legend(loc="lower right", fontsize=8)
    fig.suptitle(f"Host-GPU copy bandwidth, {CFG['machine']['name']}", x=0.02, ha="left")
    save(fig, rows, "pcie_blocks", a)


def offered(d):
    """Offered request rate of a point = (requests - 1) / span of its trace timestamps (warm-up lines excluded)."""
    import json
    t = [json.loads(l)["timestamp"] for l in open(f"{d}/aiperf_input.jsonl")][2:]
    return (len(t) - 1) / ((t[-1] - t[0]) / 1e3)


def load_curve(a):
    """Load curve: TTFT p50 and p99 vs served throughput, lat-p, prefix cache off; SLO p99 TTFT 1.5 s."""
    R = f"results/{a.tag}/{SERVING}/{F['load_curve']}"
    pts = sorted((r for r in csv.DictReader(open(f"{R}/summary.csv")) if r["trace"] == "lat-p" and not r["name"].startswith("ref")),
                 key=lambda r: offered(f"{R}/{r['name']}"))
    fig, ax = plt.subplots(figsize=(6.4, 4))
    rows = []
    for ci, (col, mk, lab) in enumerate((("ttft_p50", "o", "TTFT p50"), ("ttft_p99", "s", "TTFT p99"))):
        x = [float(r["req_s"]) for r in pts]; y = [float(r[col]) for r in pts]
        ax.plot(x, y, marker=mk, color=C[ci], label=lab)
        ax.annotate(lab, (x[-1], y[-1]), textcoords="offset points", xytext=(6, -3), color=INK, fontsize=8)
    for r in pts:
        ax.annotate(f"{offered(f'{R}/' + r['name']):.2f}", (float(r["req_s"]), float(r["ttft_p50"])),
                    textcoords="offset points", xytext=(-8, -13), color=MUTED, fontsize=7)
        rows.append(dict(name=r["name"], offered_req_s=offered(f"{R}/{r['name']}"), served_req_s=r["req_s"], ttft_p50=r["ttft_p50"],
                         ttft_p99=r["ttft_p99"], tpot_p50=r["tpot_p50"], tpot_p99=r["tpot_p99"]))
    ax.axhline(EXP["slo_ms"], color=MUTED, lw=1, ls="--"); ax.annotate(f"SLO: p99 TTFT {EXP['slo_ms'] / 1e3} s", (0.5, EXP["slo_ms"] * 1.07), color=MUTED, fontsize=8)
    ax.set(yscale="log", xlabel="served throughput (requests/s)", ylabel="TTFT (ms)",
           title=f"Latency vs throughput, lat-p 1534 in / 64 out, cache off ({label(a)})")
    ax.text(0.01, 0.72, "grey numbers: offered req/s", transform=ax.transAxes, color=MUTED, fontsize=7)
    save(fig, rows, "load_curve", a)


def prefix_sharing(a):
    """Prefix sharing: TTFT p50 gain (cache off / on) vs shared fraction f, against Amdahl 1/(1-f) and the cache_sim prediction."""
    import json
    R = f"results/{a.tag}/{SERVING}/{F['prefix_sharing']}"
    S = {r["name"]: r for r in csv.DictReader(open(f"{R}/summary.csv"))}
    P = {(r["trace"], r["policy"]): r for r in csv.DictReader(open(f"results/{a.tag}/predictions/cache_sim_pool{pool(a)}.csv"))
         if r["block"] == str(CFG["server"]["kv_block_tokens"]) and r["tier"] == "False"}
    rows = []
    for t in ("share-f00", "share-f50", "share-f95", "lec"):
        ex = [json.loads(l) for l in open(f"{R}/{t}_on/export.jsonl")]
        f = sum(r.get("shared_tokens", 0) for r in ex) / sum(r["prompt_tokens"] for r in ex)
        rows.append(dict(trace=t, shared_fraction=f, amdahl=1 / (1 - f), hit_rate_measured=float(S[f"{t}_on"]["hit_rate"]),
                         gain_measured=float(S[f"{t}_off"]["ttft_p50"]) / float(S[f"{t}_on"]["ttft_p50"]),
                         gain_predicted=float(P[(t, "off")]["ttft_p50_ms"]) / float(P[(t, "global")]["ttft_p50_ms"]),
                         ttft_p50_off=S[f"{t}_off"]["ttft_p50"], ttft_p50_on=S[f"{t}_on"]["ttft_p50"]))
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for ci, (col, mk, lab) in enumerate((("amdahl", "D", "Amdahl bound 1/(1-f)"), ("gain_predicted", "^", "predicted (cache_sim, unloaded)"),
                                         ("gain_measured", "o", "measured (TTFT p50 off / on)"))):
        ax.plot([r["shared_fraction"] for r in rows], [r[col] for r in rows], marker=mk, ls="none" if ci else ":", color=C[[3, 2, 0][ci]], label=lab)
    for r in rows:
        ax.annotate(r["trace"], (r["shared_fraction"], r["gain_measured"]), textcoords="offset points", xytext=(6, -10), color=INK, fontsize=8)
    ax.set(yscale="log", xlabel="shared prefix fraction f (tokens)", ylabel="TTFT speed-up from prefix caching (x)",
           title=f"Prefix-caching gain vs Amdahl at {EXP['rate']} req/s ({label(a)})")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, rows, "prefix_sharing", a)


def cache_pressure(a):
    """Cache pressure: token hit rate vs distinct prefixes k (uniform, cyclic, Zipf), measured vs predicted at the measured pool."""
    S = {r["trace"]: r for r in csv.DictReader(open(f"results/{a.tag}/{SERVING}/{F['cache_pressure']}/summary.csv"))}
    P = {r["trace"]: r for r in csv.DictReader(open(f"results/{a.tag}/predictions/cache_sim_pool{pool(a)}.csv"))
         if r["block"] == str(CFG["server"]["kv_block_tokens"]) and r["tier"] == "False" and r["policy"] == "global"}
    fig, ax = plt.subplots(figsize=(6.4, 4))
    rows = []
    for ci, (pre, mk, lab) in enumerate((("press-k", "o", "uniform"), ("press-cyc-k", "s", "cyclic"))):
        ks = sorted(int(t[len(pre):]) for t in S if t.startswith(pre) and t[len(pre):].isdigit())
        tr = [f"{pre}{k:03d}" for k in ks]
        ax.plot(ks, [float(S[t]["hit_rate"]) for t in tr], marker=mk, color=C[ci], label=f"{lab}, measured")
        ax.plot(ks, [float(P[t]["gpu_hit_rate"]) for t in tr], marker=mk, color=C[ci], ls="--", mfc="none", label=f"{lab}, predicted")
        rows += [dict(trace=t, k=k, hit_measured=S[t]["hit_rate"], hit_predicted=P[t]["gpu_hit_rate"], ttft_p50=S[t]["ttft_p50"],
                      ttft_p99=S[t]["ttft_p99"]) for t, k in zip(tr, ks)]
    if "press-zipf-k064" in S:
        t = "press-zipf-k064"
        ax.plot([64], [float(S[t]["hit_rate"])], marker="D", color=C[2], ls="none", label="Zipf k=64, measured")
        ax.plot([64], [float(P[t]["gpu_hit_rate"])], marker="D", color=C[2], mfc="none", ls="none", label="Zipf k=64, predicted")
        rows.append(dict(trace=t, k=64, hit_measured=S[t]["hit_rate"], hit_predicted=P[t]["gpu_hit_rate"], ttft_p50=S[t]["ttft_p50"], ttft_p99=S[t]["ttft_p99"]))
    cap = pool(a) / (1321 + 64)
    ax.axvline(cap, color=MUTED, lw=1, ls=":"); ax.annotate(f"pool holds ~{cap:.0f} prefixes", (cap, 0.02), textcoords="offset points", xytext=(4, 0), color=MUTED, fontsize=8)
    ax.set(xscale="log", xlabel="distinct 1,321-token prefixes k", ylabel="token hit rate", ylim=(-0.03, 1.03),
           title=f"Pressure cliff, pool {pool(a):,} tokens, {EXP['rate']} req/s ({label(a)})")
    ax.set_xscale("log", base=2); ax.legend(loc="lower left", fontsize=7)
    save(fig, rows, "cache_pressure", a)


def openmp_scaling(a):
    """Host memory bandwidth vs OpenMP threads: STREAM triad and block gather (4 KiB, 64 KiB, 1.5 MiB = one 16-token MHA block)."""
    S = med(f"results/{a.tag}/{F['host_memory']}/stream.csv", ["threads"], "gb_s")
    G = med(f"results/{a.tag}/{F['host_memory']}/gather.csv", ["threads", "block_bytes"], "gb_s")
    fig, ax = plt.subplots(figsize=(6.4, 4)); rows = []
    series = [("stream triad", "o", {int(k[0]): v for k, v in S.items()})]
    for bb, mk in (("4096", "s"), ("65536", "^"), ("1572864", "D")):
        series.append((f"gather, {int(bb) // 1024} KiB blocks", mk, {int(k[0]): v for k, v in G.items() if k[1] == bb}))
    for ci, (lab, mk, d) in enumerate(series):
        th = sorted(d)
        ax.errorbar(th, [d[t][0] for t in th], yerr=[[d[t][0] - d[t][1] for t in th], [d[t][2] - d[t][0] for t in th]],
                    marker=mk, color=C[ci], capsize=2, label=lab)
        rows += [dict(series=lab, threads=t, gb_s_median=d[t][0], gb_s_min=d[t][1], gb_s_max=d[t][2]) for t in th]
    ax.axvline(CFG["machine"]["cpu_cores"] + 0.5, color=MUTED, lw=1, ls=":"); ax.annotate(f"{CFG['machine']['cpu_cores']} cores | SMT", (CFG["machine"]["cpu_cores"] + 0.5, 17.8), textcoords="offset points", xytext=(4, 0), color=MUTED, fontsize=8)
    ax.set(xlabel="OpenMP threads", ylabel="host memory bandwidth (GB/s), median, min-max of 5", ylim=(0, None),
           title=f"Host memory bandwidth vs threads, {CFG['machine']['cpu_name']}")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, rows, "openmp_scaling", a)


def breakeven_measured(a):
    """Reload vs recompute measured in vLLM (probe phase of the reload trace, median over 5 prefixes x 3 runs), against the
    frozen prediction (T0 = 5 and 20 ms, B = 6.68 GB/s). Band = min-max of the per-run medians."""
    R = f"results/{a.tag}/{F['reload']}"
    runs = {"recompute (no CPU tier)": [f"{F['reload_recompute']}_r{i}" for i in range(1, EXP["repeats"] + 1)],
            "reload, pageable tier": [f"{F['reload_pageable']}_r{i}" for i in range(1, EXP["repeats"] + 1)],
            "reload, pinned tier (PR #61054)": [f"{F['reload_pinned']}_r{i}" for i in range(1, EXP["repeats"] + 1)]}
    fig, ax = plt.subplots(figsize=(6.4, 4)); rows = []
    for ci, (lab, names) in enumerate(runs.items()):
        per = {}                                       # n -> [median of each run]
        for nm in names:
            d = {}
            for r in csv.DictReader(open(f"{R}/{nm}/reload.csv")):
                if r["phase"] == "probe": d.setdefault(int(r["n"]), []).append(float(r["ttft_ms"]))
            for n, v in d.items(): per.setdefault(n, []).append(st.median(v))
        ns = sorted(per)
        m = [st.median(per[n]) for n in ns]
        ax.plot(ns, m, marker="os^"[ci], color=C[ci], label=f"{lab}, measured")
        ax.fill_between(ns, [min(per[n]) for n in ns], [max(per[n]) for n in ns], color=C[ci], alpha=0.15, lw=0)
        rows += [dict(series=lab, n=n, ttft_ms_median=st.median(per[n]), min_run=min(per[n]), max_run=max(per[n]), runs=len(per[n])) for n in ns]
    P = list(csv.DictReader(open(f"results/{a.tag}/predictions/breakeven.csv")))
    for T0, ls in zip(T0S[-2:], ("--", ":")):
        pts = [(int(r["n"]), float(r["reload_ms_predicted"])) for r in P if r["T0_ms"] == T0 and int(r["n"]) <= 3072]
        ax.plot(*zip(*pts), color=C[3], ls=ls, label=f"reload predicted, T0 = {float(T0):.0f} ms (frozen)")
    ax.set(xlabel="prefix length n (tokens)", ylabel="TTFT of the probe request (ms)",
           title=f"Reload vs recompute in vLLM 0.34, {CFG['offload']['tier_gib']} GiB CPU tier ({label(a)})")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.legend(loc="upper left", fontsize=7)
    save(fig, rows, "breakeven_measured", a)


def isolation_and_tier(a):
    """TTFT p50 and p99 per trace and policy, 3 runs (median, min-max): isolation cost without a tier, and what the 4 GiB
    CPU tier recovers. iso-t01/t04/t16 = 1/4/16 tenants, 2.9 req/s, first 100 of 600 requests discarded."""
    R = f"results/{a.tag}/{F['isolation']}"
    A = {}
    for f, tag in ((F["isolation_no_tier"], ""), (F["isolation_pinned"], " + tier pinned"), (F["isolation_pageable"], " + tier pageable")):
        for r in csv.DictReader(open(f"{R}/{f}_agg.csv")):
            tr, pol = r["name"].split("_"); A[(tr, pol + tag, r["metric"])] = (float(r["median"]), float(r["min"]), float(r["max"]))
    cases = ["off", "global", "tenant", "global + tier pinned", "tenant + tier pinned", "global + tier pageable", "tenant + tier pageable"]
    traces = EXP["isolation_traces"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4)); rows = []
    w = 0.12
    for ax, met in zip(axs, ("ttft_p50", "ttft_p99")):
        for ci, c in enumerate(cases):
            xs, ys, lo, hi = [], [], [], []
            for ti, tr in enumerate(traces):
                if (tr, c, met) not in A: continue
                v = A[(tr, c, met)]; xs.append(ti + (ci - 3) * w); ys.append(v[0]); lo.append(v[0] - v[1]); hi.append(v[2] - v[0])
                rows.append(dict(metric=met, trace=tr, case=c, median_ms=v[0], min_ms=v[1], max_ms=v[2],
                                 hit_rate=A.get((tr, c, "hit_rate"), ("",))[0]))
            col = [MUTED] + C + [C[2], C[3]]
            ax.bar(xs, ys, w, yerr=[lo, hi], capsize=2, color=col[ci], alpha=0.55 if "pageable" in c else 1,
                   hatch="//" if "pageable" in c else None, label=c)
        ax.set_xticks(range(len(traces)), [f"{int(t[5:])} tenant" + "s" * (int(t[5:]) > 1) for t in traces]); ax.set_yscale("log")
        ax.set(ylabel=f"TTFT {met[-3:]} (ms)", title=f"TTFT {met[-3:]}, median of 3 runs (min-max)")
    axs[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(1.1, -0.1), ncol=4)
    fig.suptitle(f"Cost of per-tenant isolation and recovery by the {CFG['offload']['tier_gib']} GiB CPU tier ({label(a)}, {EXP['rate']} req/s)", fontsize=10)
    save(fig, rows, "isolation_and_tier", a)


def clock_timeline(a):
    """GPU SM clock, temperature and power over one full isolation repeat (rep 1: 9 + 6 + 2 points), with the GEMM canary
    (TFLOPS) at the start and end of each server session. Shows the thermal drift the canary bounds."""
    import glob, datetime as dt
    T = []
    for f in glob.glob(f"results/{a.tag}/telemetry/{F['isolation']}/rep1/*.csv"):
        for r in csv.reader(open(f)):
            try: T.append((dt.datetime.strptime(r[0].strip()[:19], "%Y/%m/%d %H:%M:%S"), float(r[1]), float(r[5]), float(r[4])))
            except (ValueError, IndexError): pass
    T.sort(); t0 = T[0][0]; mins = lambda t: (t - t0).total_seconds() / 60
    K = [r for r in csv.DictReader(open(f"results/{a.tag}/canary.csv")) if r["label"].startswith("isolation_rep1_")]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    a1.plot([mins(x[0]) for x in T], [x[1] for x in T], ".", ms=1, color=C[0], label="SM clock (MHz)")
    a1.set(ylabel="SM clock (MHz)"); b = a1.twinx(); b.grid(False)
    b.plot([mins(dt.datetime.fromisoformat(k["time"])) for k in K], [float(k["tflops"]) for k in K], "D", color=C[1], label="canary TFLOPS")
    b.set_ylabel("canary GEMM (TFLOPS)", color=C[1]); b.set_ylim(14, 17)
    a2.plot([mins(x[0]) for x in T], [x[2] for x in T], ".", ms=1, color=C[2]); a2.set(ylabel="temperature (C)", xlabel="minutes into repeat 1")
    c = a2.twinx(); c.grid(False); c.plot([mins(x[0]) for x in T], [x[3] for x in T], ".", ms=1, color=C[3], alpha=0.5); c.set_ylabel("power (W)", color=C[3])
    fig.suptitle(f"GPU clock, temperature and power during one isolation repeat ({label(a)})", fontsize=10)
    rows = [dict(minutes=round(mins(x[0]), 3), sm_mhz=x[1], temp_c=x[2], power_w=x[3]) for x in T]
    save(fig, rows, "clock_timeline", a)


FIGS = ["roofline", "breakeven_predicted", "pcie_blocks", "openmp_scaling", "load_curve", "prefix_sharing", "cache_pressure",
        "breakeven_measured", "isolation_and_tier", "clock_timeline"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figs", nargs="+", choices=["all"] + FIGS)
    ap.add_argument("--tag", default=CFG["tag"])
    a = ap.parse_args()
    for f in (FIGS if a.figs == ["all"] else a.figs): globals()[f](a)
