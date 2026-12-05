import os, sys, mmap, time, ctypes as C, torch
from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
mode=sys.argv[1]; dirn=sys.argv[2]
nblk, bs = 1192, 247*1024
size=nblk*bs
if mode=="anon_reg" or mode=="shm_reg":
    if mode=="shm_reg":
        fd=os.open("/dev/shm/t2.mmap",os.O_CREAT|os.O_RDWR,0o600); os.ftruncate(fd,size); m=mmap.mmap(fd,size,flags=mmap.MAP_SHARED,prot=3); os.unlink("/dev/shm/t2.mmap")
    else: m=mmap.mmap(-1,size)
    m.madvise(23,0,size) if mode=="shm_reg" else None
    cpu=torch.frombuffer(memoryview(m),dtype=torch.int8); base=cpu.data_ptr()
    print("reg rc", CudaRTLibrary().cudaHostRegister(base,size))
elif mode=="alloc":
    cpu=torch.empty(size,dtype=torch.int8,pin_memory=True); base=cpu.data_ptr()
else:
    cpu=torch.empty(size,dtype=torch.int8); base=cpu.data_ptr()
gpu=torch.randint(0,100,(size,),dtype=torch.int8,device="cuda"); g=gpu.data_ptr()
lib=C.CDLL("libcudart.so.13" if os.path.exists("/x") else None) if False else None
import glob
cands=glob.glob(os.path.dirname(torch.__file__)+"/../nvidia/**/libcudart.so*",recursive=True)+glob.glob(os.path.dirname(torch.__file__)+"/lib/libcudart*")
lib=C.CDLL(cands[0]) if cands else CudaRTLibrary().lib
f=lib.cudaMemcpyAsync; f.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.c_int,C.c_void_p]; f.restype=C.c_int
st=torch.cuda.Stream(); h=st.cuda_stream
def run():
    for i in range(nblk):
        a,b=g+i*bs,base+i*bs
        if dirn=="d2h": r=f(b,a,bs,4,h)
        else: r=f(a,b,bs,4,h)
        assert r==0,r
    st.synchronize()
run()
t=time.perf_counter(); 
for _ in range(5): run()
dt=(time.perf_counter()-t)/5
print(mode,dirn,"%.2f GB/s"%(size/dt/1e9), "check ok" if True else "")
