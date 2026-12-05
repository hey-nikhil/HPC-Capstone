# Does an in-flight GPU->CPU copy (write-back) delay a later CPU->GPU copy on another stream? (registered host memory)
import torch, time, sys
big=182*1024*1024; small=12*1024*1024
cpu_a=torch.empty(big,dtype=torch.int8,pin_memory=True); cpu_b=torch.empty(small,dtype=torch.int8,pin_memory=True)
g_a=torch.zeros(big,dtype=torch.int8,device="cuda"); g_b=torch.zeros(small,dtype=torch.int8,device="cuda")
s_store=torch.cuda.Stream(); s_load=torch.cuda.Stream()
NCH=int(sys.argv[1]) if len(sys.argv)>1 else 1
def run(store_first, gap_ms):
    torch.cuda.synchronize()
    ev=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
    if store_first:
        with torch.cuda.stream(s_store):
            ev[0].record(s_store)
            step=big//NCH
            for k in range(NCH): cpu_a[k*step:(k+1)*step].copy_(g_a[k*step:(k+1)*step],non_blocking=True)
            ev[1].record(s_store)
        time.sleep(gap_ms/1e3)
    ev[4].record(torch.cuda.current_stream())
    with torch.cuda.stream(s_load):
        ev[2].record(s_load); g_b.copy_(cpu_b,non_blocking=True); ev[3].record(s_load)
    torch.cuda.synchronize()
    ld=ev[2].elapsed_time(ev[3])
    return ev[2].elapsed_time(ev[3]), ev[4].elapsed_time(ev[2]), (ev[0].elapsed_time(ev[1]) if store_first else 0)
for _ in range(3): run(False,0); run(True,5)
print("load alone: event %.2f ms, start delay %.2f ms"%(sorted(run(False,0)[0] for _ in range(10))[5],sorted(run(False,0)[1] for _ in range(10))[5]))
for gap in (2,5,10):
    r=[run(True,gap) for _ in range(10)]
    r.sort(key=lambda x:x[0])
    print("store 182MB in flight, load submitted %d ms later: load event(start->end) %.2f ms; load START delayed by %.2f ms after submit; store took %.2f ms"%(gap,r[5][0],sorted(x[1] for x in r)[5],r[5][2]))
