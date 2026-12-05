import os, sys, mmap, time, ctypes as C, torch
from vllm import _custom_ops as ops
from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
mode=sys.argv[1]
bs=247*1024
maxblk=1300
size=maxblk*bs
fd=os.open("/dev/shm/lat.mmap",os.O_CREAT|os.O_RDWR,0o600); os.ftruncate(fd,size)
m=mmap.mmap(fd,size,flags=mmap.MAP_SHARED,prot=3); os.unlink("/dev/shm/lat.mmap"); m.madvise(23,0,size)
cpu=torch.frombuffer(memoryview(m),dtype=torch.int8); base=cpu.data_ptr()
if mode=="reg":
    lib=CudaRTLibrary().lib
    assert lib.cudaHostRegister(C.c_void_p(base),C.c_size_t(size),2)==0
    dp=C.c_void_p(); lib.cudaHostGetDevicePointer(C.byref(dp),C.c_void_p(base),0); base=dp.value
gpu=torch.zeros(size,dtype=torch.int8,device="cuda"); g=gpu.data_ptr()
st=torch.cuda.Stream()

ev=lambda: torch.cuda.Event(enable_timing=True)
def cold(n, idle):
    a=[g+i*bs for i in range(n)]; b=[base+i*bs for i in range(n)]
    S=torch.tensor(b,dtype=torch.int64);D=torch.tensor(a,dtype=torch.int64);Z=torch.full((n,),bs,dtype=torch.int64)
    torch.cuda.synchronize(); time.sleep(idle)
    t=time.perf_counter()
    st.wait_stream(torch.cuda.current_stream())
    e0,e1=ev(),ev()
    with torch.cuda.stream(st):
        e0.record(st); ops.swap_blocks_batch(S,D,Z,False); e1.record(st)
    while not e1.query(): time.sleep(0.002)
    return (time.perf_counter()-t)*1e3, e0.elapsed_time(e1)
for idle in (0.0,0.01,0.1,1.3):
    for n in (2,32):
        v=[cold(n,idle) for _ in range(12)][2:]
        print(mode,"idle %.2fs"%idle,n,"blocks: submit->done median %.2f ms, event %.2f ms"%(sorted(x[0] for x in v)[len(v)//2],sorted(x[1] for x in v)[len(v)//2]))
