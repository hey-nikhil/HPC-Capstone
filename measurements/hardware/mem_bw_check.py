"""mem_bw_check.py: 10-second sanity check of achieved memory bandwidth and fp16 matmul on this GPU.
Compare against the estimates in the measurement playbook (~192 GB/s peak, ~20 TFLOP/s fp16). These are
*achieved* numbers, so expect ~85-95% of the bandwidth peak and whatever canary_gemm.py reports for matmul.
Read-only: allocates ~1 GB, does not touch any setting. Run on an idle GPU (see system_baseline.sh).
Usage: python3 measurements/hardware/mem_bw_check.py [--seconds 3] [--out results/<tag>/ceilings.csv]
"""
import argparse, subprocess, time
import torch

ap = argparse.ArgumentParser(); ap.add_argument("--seconds", type=float, default=3.0)
ap.add_argument("--out", default="", help="also write one CSV row of the results here (the roofline ceilings)")
a = ap.parse_args(); r = {}

def smi(f):
    try: return subprocess.check_output(["nvidia-smi", f"--query-gpu={f}", "--format=csv,noheader,nounits", "-i", "0"], text=True).strip()
    except Exception: return "NA"

def timed(fn, seconds):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    n, t0 = 0, time.time(); s.record()
    while time.time() - t0 < seconds:
        for _ in range(10): fn()
        n += 10
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / 1e3, n

print(f"before: sm={smi('clocks.sm')} MHz temp={smi('temperature.gpu')} C power={smi('power.draw')} W util={smi('utilization.gpu')}%")
if int(smi("utilization.gpu") or 0) > 20: print("WARNING: GPU already busy, results will be low")

# device-to-device copy: 2 x bytes moved per element (read + write)
nbytes = 256 * 2**20
x = torch.empty(nbytes // 2, dtype=torch.float16, device="cuda"); y = torch.empty_like(x)
sec, n = timed(lambda: y.copy_(x), a.seconds)
r["copy_gb_s"] = 2 * nbytes * n / sec / 1e9
print(f"copy bandwidth: {r['copy_gb_s']:.1f} GB/s  (peak est ~192)")
# pure read (sum reduction) is closer to what decode attention does
sec, n = timed(lambda: x.sum(), a.seconds)
r["read_gb_s"] = nbytes * n / sec / 1e9
print(f"read  bandwidth: {r['read_gb_s']:.1f} GB/s")
del x, y

for dt, name in ((torch.float16, "fp16"), (torch.float32, "fp32")):
    N = 4096
    p = torch.randn(N, N, device="cuda", dtype=dt); q = torch.randn(N, N, device="cuda", dtype=dt)
    sec, n = timed(lambda: p @ q, a.seconds)
    r[f"matmul_{name}_tflops"] = 2 * N**3 * n / sec / 1e12
    print(f"matmul {name} 4096^3: {r[f'matmul_{name}_tflops']:.2f} TFLOP/s")
print(f"after:  sm={smi('clocks.sm')} MHz temp={smi('temperature.gpu')} C power={smi('power.draw')} W")
if a.out:
    import csv, os
    r.update(time=time.strftime("%Y-%m-%dT%H:%M:%S"), seconds=a.seconds, sm_mhz_after=smi("clocks.sm"), temp_c_after=smi("temperature.gpu"))
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(r))
        if new: w.writeheader()
        w.writerow(r)
