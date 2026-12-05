import sys,re,statistics as st
ex={};sub={};rows=[]
for l in open(sys.argv[1]):
    t,rest=l.split(" ",1); t=float(t); m=re.search(r"job=(\d+)",rest); j=int(m.group(1)) if m else None
    if "submit-enter" in rest: ex[j]=(t,int(re.search(r"blocks=(\d+)",rest).group(1)))
    elif "submit-exit" in rest: sub[j]=t
    elif "poll-done" in rest and j in sub:
        g=float(re.search(r"gpu_ms=([\d.]+)",rest).group(1)); rows.append((ex[j][1],(sub[j]-ex[j][0])*1e3,(t-sub[j])*1e3,g))
by={}
for b,s,w,g in rows: by.setdefault(b,[]).append((s,w,g))
print("blocks  n  submit_ms  submit->done_ms  event_gpu_ms")
for b in sorted(by)[:12]:
    v=by[b]; print("%5d %3d %8.2f %12.2f %12.2f"%(b,len(v),st.median(x[0] for x in v),st.median(x[1] for x in v),st.median(x[2] for x in v)))
