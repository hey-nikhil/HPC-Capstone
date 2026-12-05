import re, statistics as st
for f in ("dbg2_wb24","dbg3_wb24"):
    S=[]
    for l in open(f"results/mha/writeback/{f}.log"):
        if l.startswith("store"):
            d={a:float(b) for a,b in re.findall(r"(\w+)=([-\d.]+)", l)}
            if d["MB"]>100: S.append(d)
    v=sorted((d["t_seen"]-d["t_submit"])*1e3 for d in S)
    print(f,"big stores submit->seen p50 %.0f p90 %.0f ms"%(v[len(v)//2],v[int(.9*len(v))]))