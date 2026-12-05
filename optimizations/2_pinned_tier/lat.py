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
def once(n, d2h):
    a=[g+i*bs for i in range(n)]; b=[base+i*bs for i in range(n)]
    S,D=(a,b) if d2h else (b,a)
    S=torch.tensor(S,dtype=torch.int64);D=torch.tensor(D,dtype=torch.int64);Z=torch.full((n,),bs,dtype=torch.int64)
    torch.cuda.synchronize(); t=time.perf_counter()
    with torch.cuda.stream(st): ops.swap_blocks_batch(S,D,Z,False)
    st.synchronize(); return (time.perf_counter()-t)*1e3
for d2h in (False,True):
    for n in (2,8,32,128,512,1192):
        for _ in range(3): once(n,d2h)
        v=sorted(once(n,d2h) for _ in range(15))[7]
        print(mode,"D2H" if d2h else "H2D",n,"blocks %.1f MB: %.2f ms (%.2f GB/s)"%(n*bs/1e6,v,n*bs/1e6/v))
