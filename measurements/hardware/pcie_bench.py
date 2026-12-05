#!/usr/bin/env python3
"""pcie_bench.py: delivered host<->GPU copy bandwidth, timed with CUDA events.

    python measurements/hardware/pcie_bench.py sweep   --label idle                 # size sweep, pinned vs pageable, H2D and D2H
    python measurements/hardware/pcie_bench.py overlap --label idle                 # pinned H2D copy while a GEMM runs on another stream

Each function runs alone. Output: results/<tag>/pcie/<cmd>_<label>.csv (+ .json manifest). Skips if the CSV exists (--force to redo).
Why this matters: B in "reload = T0 + n*s/B" is the delivered bandwidth. Small copies are dominated by the fixed
launch cost (that is T0), big ones by the link, so the curve over size shows both.
"""
import argparse, csv, json, os, statistics as st, subprocess, time
import torch
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../config"))   # config/
from config import CFG, RES

OUT = f"{RES}/{CFG['folders']['pcie']}"
SIZES = [2 ** k for k in range(12, 31)]           # 4 KiB .. 1 GiB
TRIAL_BYTES = 256 * 2 ** 20                       # each trial moves about this much, so small copies get many iterations


def smi(fields):
    return subprocess.check_output(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits", "-i", "0"], text=True).strip()


def timed(fn, iters):
    """Run fn() iters times between two CUDA events; return ms per call."""
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(); a.record()
    for _ in range(iters):
        fn()
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b) / iters


def host_buf(n, pinned):
    return torch.empty(n, dtype=torch.uint8, pin_memory=pinned).fill_(1)    # fill_ touches the pages (no lazy allocation)


def sweep(a):
    rows = []
    for mem in ("pinned", "pageable"):
        for direction in ("H2D", "D2H"):
            for n in SIZES:
                h, d = host_buf(n, mem == "pinned"), torch.empty(n, dtype=torch.uint8, device="cuda")
                fn = (lambda: d.copy_(h, non_blocking=True)) if direction == "H2D" else (lambda: h.copy_(d, non_blocking=True))
                iters = max(1, TRIAL_BYTES // n)
                timed(fn, min(iters, 5))                                     # warm-up
                for t in range(a.trials):
                    ms = timed(fn, iters)
                    rows.append(dict(memory=mem, direction=direction, bytes=n, trial=t, ms_per_copy=ms, gb_s=n / ms / 1e6))
                del h, d
            print(mem, direction, "done", flush=True)
    return rows


def overlap(a, n=64 * 2 ** 20, mm=4096):
    """Pinned H2D copy of n bytes on its own stream, alone vs while GEMMs run on the default stream.
    Reports copy GB/s and how much the GEMM slows down."""
    h, d = host_buf(n, True), torch.empty(n, dtype=torch.uint8, device="cuda")
    x = torch.randn(mm, mm, device="cuda", dtype=torch.half)
    cs = torch.cuda.Stream()
    gemm_n = 30
    def gemms():
        for _ in range(gemm_n): x @ x
    def copy():
        with torch.cuda.stream(cs):
            d.copy_(h, non_blocking=True)
    rows = []
    for t in range(a.trials + 1):                                           # trial 0 = warm-up, dropped below
        gemm_ms = timed(gemms, 1)                                           # GEMM alone
        copy_ms = timed(lambda: (copy(), cs.synchronize()), 20)             # copy alone
        # both: queue GEMMs, then copies on the other stream; time the copies with events on cs
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        g0, g1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(); g0.record()
        gemms(); g1.record()
        with torch.cuda.stream(cs):
            e0.record()
            for _ in range(20): d.copy_(h, non_blocking=True)
            e1.record()
        torch.cuda.synchronize()
        both_copy_ms, both_gemm_ms = e0.elapsed_time(e1) / 20, g0.elapsed_time(g1)
        if t:
            rows.append(dict(trial=t, bytes=n, copy_alone_gb_s=n / copy_ms / 1e6, copy_with_gemm_gb_s=n / both_copy_ms / 1e6,
                             gemm_alone_ms=gemm_ms, gemm_with_copy_ms=both_gemm_ms))
    return rows


def summary(rows, keys):
    for k in keys:
        v = [r[k] for r in rows]
        print(f"  {k}: median {st.median(v):.3f}  min {min(v):.3f}  max {max(v):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sweep", "overlap"])
    ap.add_argument("--label", default="idle", help="e.g. idle or under_canary (run canary_gemm.py beside it)")
    ap.add_argument("--trials", type=int, default=CFG["hardware"]["trials"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/{a.cmd}_{a.label}.csv"
    if os.path.exists(path) and not a.force:
        raise SystemExit(f"{path} exists (use --force)")
    t0 = time.strftime("%Y-%m-%dT%H:%M:%S")
    rows = sweep(a) if a.cmd == "sweep" else overlap(a)
    link = smi("pcie.link.gen.current,pcie.link.width.current,clocks.sm,temperature.gpu,power.draw")   # read right after the load
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(dict(cmd=a.cmd, label=a.label, trials=a.trials, start=t0, torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                   smi_after_run="gen,width,sm_mhz,temp_c,power_w = " + link, trial_bytes=TRIAL_BYTES,
                   method="CUDA events around N back-to-back copies; warm-up discarded; GB/s = 1e9 bytes/s"),
              open(path.replace(".csv", ".json"), "w"), indent=1)
    print("wrote", path, "| link/clock after run:", link)
    if a.cmd == "overlap":
        summary(rows, ["copy_alone_gb_s", "copy_with_gemm_gb_s", "gemm_alone_ms", "gemm_with_copy_ms"])
