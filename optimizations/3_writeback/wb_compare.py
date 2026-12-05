# Write-back: compare pinned reload with and without write-back scheduling, and find the break-even against recompute.
# Per n: median over all probe requests of the 3 runs (same method as breakeven_measured.csv: probe = the reload / recompute request).
import csv, statistics as st, sys, pathlib
M = pathlib.Path("results/mha/reload")
SETS = {"recompute (no tier)": "reload_notier_r{}", "pinned control (dbg on)": "reload_tier4_pr61054_dbgwb_ctl_r{}",
        "wb v1 poll-pumped (dbg on)": "reload_tier4_pr61054_dbgwb_wb24_r{}", "wb v3 pump thread (dbg on)": "reload_tier4_pr61054_dbgwb3_wb24_r{}"}
def load(pat):
    d = {}
    for r in (1, 2, 3):
        for row in csv.DictReader(open(M / pat.format(r) / "reload.csv")):
            if row["phase"] == "probe": d.setdefault(int(row["n"]), []).append(float(row["ttft_ms"]))
    return d
data = {k: load(v) for k, v in SETS.items()}
ns = sorted(data["recompute (no tier)"])
out = [["n"] + [f"{k} p50" for k in SETS] + [f"{k} p25-p75" for k in list(SETS)[1:]]]
for n in ns:
    row = [n]
    for k in SETS: row.append(round(st.median(data[k][n]), 1))
    for k in list(SETS)[1:]:
        v = sorted(data[k][n]); row.append(f"{v[len(v)//4]:.1f}-{v[3*len(v)//4]:.1f}")
    out.append(row)
def crossing(k):
    rec = {n: st.median(data["recompute (no tier)"][n]) for n in ns}; rl = {n: st.median(data[k][n]) for n in ns}
    for a, b in zip(ns, ns[1:]):
        da, db = rl[a] - rec[a], rl[b] - rec[b]
        if da > 0 >= db: return round(a + (b - a) * da / (da - db))
    return None if rl[ns[0]] > rec[ns[0]] else ns[0]
w = csv.writer(open("results/mha/writeback/writeback_compare.csv", "w")); w.writerows(out)
for r in out: print(*r, sep="\t")
for k in list(SETS)[1:]: print("break-even n* vs recompute:", k, crossing(k))
