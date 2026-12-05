"""canary_gemm.py: a fixed 2-second fp16 matmul that tells you how fast the GPU is *right now*.

Run it before and after every sweep point. If the TFLOPS differ from the cold-start value by more than
~10%, the laptop was throttling and that point is flagged (or re-run). It also warms the GPU to steady
state, which is why `--seconds 180` is the warm-up step before a campaign.
Usage: python3 run/canary_gemm.py --label before_e3_q05 --out results/telemetry/canary.csv
"""
import argparse, csv, os, subprocess, time
import torch

def smi(field):
    try:
        return subprocess.check_output(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits", "-i", "0"], text=True).strip()
    except Exception:
        return "NA"

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=2.0)
ap.add_argument("--n", type=int, default=4096)
ap.add_argument("--label", default="canary")
ap.add_argument("--out", default="")
a = ap.parse_args()

x = torch.randn(a.n, a.n, device="cuda", dtype=torch.float16)
y = torch.randn(a.n, a.n, device="cuda", dtype=torch.float16)
for _ in range(5): x @ y                      # warm-up (cuBLAS init, clocks up)
torch.cuda.synchronize()
start = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
iters, t0 = 0, time.time()
start.record()
while time.time() - t0 < a.seconds:
    for _ in range(10): x @ y
    iters += 10
end.record(); torch.cuda.synchronize()
ms = start.elapsed_time(end)
tflops = 2 * a.n ** 3 * iters / (ms / 1e3) / 1e12
row = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), label=a.label, tflops=round(tflops, 2),
           sm_clock_mhz=smi("clocks.sm"), temp_c=smi("temperature.gpu"), power_w=smi("power.draw"))
print(row)
if a.out:
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        if new: w.writeheader()
        w.writerow(row)
