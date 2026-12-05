import torch, sys
for pinned in (True, False):
  for mb in (1, 16, 64, 256, 1024):
    x = torch.empty(mb<<20, dtype=torch.uint8, pin_memory=pinned); y = torch.empty_like(x, device="cuda")
    for _ in range(3): y.copy_(x, non_blocking=True)   # warm-up
    s,e = torch.cuda.Event(True), torch.cuda.Event(True); torch.cuda.synchronize(); s.record()
    for _ in range(10): y.copy_(x, non_blocking=True)
    e.record(); torch.cuda.synchronize()
    print(f"{'pinned ' if pinned else 'pageable'} {mb:5d} MB  {10*(mb<<20)/(s.elapsed_time(e)/1e3)/1e9:5.2f} GB/s")