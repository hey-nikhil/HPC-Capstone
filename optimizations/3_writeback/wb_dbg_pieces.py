import re, statistics as st
rows=[]
for l in open("results/mha/writeback/dbg2_wb24.log"):
    k=l.split()[0]
    d={a:b for a,b in re.findall(r"(\w+)=(\S+)", l)}
    rows.append((k,d))
P=[float(d["issue_ms"]) for k,d in rows if k=="piece"]
print("pieces",len(P),"issue_ms p50 %.2f p90 %.2f max %.1f total_s %.1f"%(st.median(P),sorted(P)[int(.9*len(P))],max(P),sum(P)/1e3))
G=[(d["p50_ms"],d["p90_ms"],d["max_ms"]) for k,d in rows if k=="poll_gaps"]
print("poll gap windows (p50,p90,max ms):",G[:12])
# time of first piece per store vs poll: gap between consecutive pieces of same job
last={}; gaps=[]
for k,d in rows:
    if k=="piece":
        j=d["job"]; t=float(d["t_issue"])
        if j in last: gaps.append((t-last[j])*1e3)
        last[j]=t
gaps.sort(); print("gap between pieces of one store: p50 %.1f p90 %.1f ms (a 24 MiB piece takes ~3.9 ms)"%(gaps[len(gaps)//2],gaps[int(.9*len(gaps))]))