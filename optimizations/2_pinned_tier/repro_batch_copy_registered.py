import os, sys, mmap, time, ctypes, torch
from vllm import _custom_ops as ops
from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
mode = sys.argv[1]       # swap | torch
dirn = sys.argv[2]       # d2h | h2d
reg = sys.argv[3] == "reg"
anyorder = len(sys.argv) > 4 and sys.argv[4] == "any"
nblk, bs = 64, 256*1024
size = nblk*bs*4
fd = os.open("/dev/shm/t_pin.mmap", os.O_CREAT|os.O_RDWR, 0o600); os.ftruncate(fd, size)
m = mmap.mmap(fd, size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ|mmap.PROT_WRITE)
os.environ.get("NOUNLINK") or os.unlink("/dev/shm/t_pin.mmap")
os.environ.get("NOPOP") or m.madvise(23, 0, size)
cpu = torch.frombuffer(memoryview(m), dtype=torch.int8)
base = cpu.data_ptr()
if os.environ.get("ANON"):
    m=mmap.mmap(-1,size); cpu=torch.frombuffer(memoryview(m),dtype=torch.int8); base=cpu.data_ptr()
if os.environ.get("HOSTALLOC"):
    cpu=torch.empty(size,dtype=torch.int8,pin_memory=True); base=cpu.data_ptr(); m=cpu
if os.environ.get("FLAGS") and reg:
    import ctypes as C
    lib=CudaRTLibrary(); f=lib.funcs["cudaHostRegister"] if hasattr(lib,"funcs") else None
    r=lib.lib.cudaHostRegister(C.c_void_p(base),C.c_size_t(size),C.c_uint(int(os.environ["FLAGS"]))); print("register flags rc",r); reg=False
if reg:
    r = CudaRTLibrary().cudaHostRegister(base, size); print("register rc", r)
gpu = torch.arange(nblk*bs, dtype=torch.int64, device="cuda").to(torch.int8)[: nblk*bs] if False else torch.randint(0,100,(nblk*bs,),dtype=torch.int8,device="cuda")
g = gpu.data_ptr()
if os.environ.get("DEVPTR"):
    import ctypes as C
    lib=CudaRTLibrary().lib
    dp=C.c_void_p(); r=lib.cudaHostGetDevicePointer(C.byref(dp),C.c_void_p(base),0); print("devptr rc",r,hex(base),hex(dp.value or 0))
    base=dp.value

src=[];dst=[]
for i in range(nblk):
    a, b = g+i*bs, base+(nblk-1-i)*bs
    if dirn=="d2h": src.append(a); dst.append(b)
    else: src.append(b); dst.append(a)
S=torch.tensor(src,dtype=torch.int64); D=torch.tensor(dst,dtype=torch.int64); Z=torch.full((nblk,),bs,dtype=torch.int64)
st = torch.cuda.Stream()
torch.cuda.synchronize()
if mode=="torch":
    cg=torch.frombuffer(memoryview(m),dtype=torch.int8)
    with torch.cuda.stream(st):
        if dirn=="d2h": cg[:nblk*bs].copy_(gpu, non_blocking=True)
        else: gpu.copy_(cg[:nblk*bs], non_blocking=True)
else:
  with torch.cuda.stream(st):
    ops.swap_blocks_batch(S,D,Z,anyorder)
st.synchronize(); torch.cuda.synchronize()
print("OK", mode, dirn, reg, anyorder)
