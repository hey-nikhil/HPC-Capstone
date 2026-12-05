import re, statistics as st, collections
def parse(p):
    out=[]
    for l in open(p):
        d={k:float(v) for k,v in re.findall(r"(\w+)=([-\d.]+)", l)}; d["kind"]=l.split()[0]; out.append(d)
    return out
for name in ("ctl","wb24"):
    rows=parse(f"results/mha/writeback/dbg_{name}.log")
    S=[r for r in rows if r["kind"]=="store" and r["MB"]>100]
    print(name, "big stores", len(S))
    for key,f in (("gpu_ms",lambda r:r["gpu_ms"]),("start_delay_ms",lambda r:r["start_delay_ms"]),("submit->seen_ms",lambda r:(r["t_seen"]-r["t_submit"])*1e3),("submit->first_ms",lambda r:(r["t_first"]-r["t_submit"])*1e3)):
        v=sorted(f(r) for r in S); print("  %-16s p50 %8.2f p90 %8.2f"%(key,st.median(v),v[int(.9*(len(v)-1))]))
    # gap between consecutive jobs (any kind) host time
    t=[(r["t_submit"],r["kind"],r["MB"]) for r in rows]
    # loads: how many big stores are 'seen' after the next load was submitted
    loads=[r for r in rows if r["kind"]=="load" and r["MB"]>1]
    over=0
    for L in loads:
        over+=any(r["kind"]=="store" and r["t_submit"]<L["t_submit"]<r["t_seen"] for r in rows)
    print("  loads submitted while some store job not yet seen: %d of %d"%(over,len(loads)))