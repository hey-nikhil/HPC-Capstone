# Write-back diagnosis: per-load start delay / copy time / submit->seen, from the VLLM_KV_OFFLOAD_DBG logs.
import re, statistics as st, sys, collections
def parse(p):
    rows = []
    for l in open(p):
        if l.split()[0] not in ("store", "load"): continue
        m = dict(re.findall(r"(\w+)=([-\d.]+)", l)); m["kind"] = l.split()[0]; rows.append({k: (float(v) if k != "kind" else v) for k, v in m.items()})
    return rows
for name in sys.argv[1:] or ("ctl", "wb24"):
    rows = parse(f"results/mha/writeback/dbg{name}.log" if name.startswith("3") else f"results/mha/writeback/dbg_{name}.log")
    loads = [r for r in rows if r["kind"] == "load" and r["MB"] > 1]
    print(f"== {name}: {len(loads)} loads, {sum(r['kind']=='store' for r in rows)} stores")
    b = collections.defaultdict(list)
    for r in loads: b[min(3072, round(r["MB"] * 1e6 / 98304 / 128) * 128) if False else round(r["MB"] / 6) * 6].append(r)
    print("MB(~)  n  start_delay_ms(p50,p90)  gpu_copy_ms(p50)  submit->seen_ms(p50)")
    for k in sorted(b):
        v = b[k]; sd = sorted(x["start_delay_ms"] for x in v)
        print(f"{k:4d} {len(v):3d}  {st.median(sd):6.2f} {sd[int(.9*(len(sd)-1))]:6.2f}   {st.median(x['gpu_ms'] for x in v):6.2f}   {st.median((x['t_seen']-x['t_submit'])*1e3 for x in v):7.2f}")
