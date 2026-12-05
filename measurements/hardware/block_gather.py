#!/usr/bin/env python3
"""block_gather.py: same bytes to the GPU as one copy vs many block copies (the vLLM small-block penalty).

    python measurements/hardware/block_gather.py --label idle

Moves about TOTAL = 256 MiB (n_blocks * block, so 192 KiB blocks move slightly less) from a 1 GiB pinned host pool to the GPU, 4 ways, for each block size:
  one      one contiguous copy (the ceiling, = pcie_bench)
  direct   one async copy per block, blocks taken from random places in the pool (what a paged CPU tier must do)
  staged   CPU gather into a pinned staging buffer (torch.index_select, all CPU threads), then ONE copy
  (direct_launch_ms = CPU time just to issue the copies: if it is close to total time, the copy path is launch-bound)
Block = tokens_per_block * s. MHA (s = 96 KiB), 16-token vLLM block = 1.5 MiB. GQA/MQA at 12 KiB: 16 tokens = 192 KiB.
Output: results/<tag>/block_gather/block_gather_<label>.csv + .json. CUDA events time the GPU side; the loop is Python, so
per-copy cost includes the PyTorch call (about 5-10 us); that is part of what a real engine pays too, but say so.
"""
import argparse, csv, json, os, statistics as st, subprocess, time
import torch
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../config"))   # config/
from config import CFG, RES

OUT = f"{RES}/{CFG['folders']['block_gather']}"
TOTAL = 256 * 2 ** 20
POOL = 2 ** 30
BLOCKS = CFG["hardware"]["gather_blocks"]   # 196608 = 16 tokens GQA/MQA, 1572864 = 16 tokens MHA


def gpu_time(fn):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(); a.record(); t0 = time.perf_counter()
    fn()
    launch_ms = (time.perf_counter() - t0) * 1e3     # CPU time spent inside fn (issuing work)
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b), launch_ms


def run(trials):
    pool = torch.empty(POOL, dtype=torch.uint8, pin_memory=True).fill_(1)
    stage = torch.empty(TOTAL, dtype=torch.uint8, pin_memory=True)
    dst = torch.empty(TOTAL, dtype=torch.uint8, device="cuda")
    g = torch.Generator().manual_seed(766)
    rows = []

    def add(variant, block, ms, launch):
        moved = TOTAL if variant == "one" else (TOTAL // block) * block      # bytes actually moved (block may not divide TOTAL)
        rows.append(dict(variant=variant, block_bytes=block, n_blocks=TOTAL // block, moved_bytes=moved, ms=ms,
                         launch_ms=launch, gb_s=moved / ms / 1e6))

    one = lambda: dst.copy_(pool[:TOTAL], non_blocking=True)
    for _ in range(2): gpu_time(one)
    for t in range(trials):
        ms, l = gpu_time(one); add("one", TOTAL, ms, l)
    for block in BLOCKS:
        nb, npool = TOTAL // block, POOL // block
        idx = torch.randint(0, npool, (nb,), generator=g)
        il = idx.tolist()
        blocks_view = pool[:npool * block].view(npool, block)
        def direct():
            for i in range(nb):
                dst[i * block:(i + 1) * block].copy_(pool[il[i] * block:(il[i] + 1) * block], non_blocking=True)
        def staged():
            torch.index_select(blocks_view, 0, idx, out=stage[:nb * block].view(nb, block))
            dst[:nb * block].copy_(stage[:nb * block], non_blocking=True)
        for name, fn in (("direct", direct), ("staged", staged)):
            gpu_time(fn)                                           # warm-up
        for t in range(trials):                                    # interleave the two variants (ABAB)
            for name, fn in (("direct", direct), ("staged", staged)):
                ms, l = gpu_time(fn); add(name, block, ms, l)
        print("block", block, "done", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="idle")
    ap.add_argument("--trials", type=int, default=CFG["hardware"]["trials"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/block_gather_{a.label}.csv"
    if os.path.exists(path) and not a.force:
        raise SystemExit(f"{path} exists (use --force)")
    t0 = time.strftime("%Y-%m-%dT%H:%M:%S")
    rows = run(a.trials)
    smi = subprocess.check_output(["nvidia-smi", "--query-gpu=pcie.link.gen.current,pcie.link.width.current,clocks.sm,temperature.gpu,power.draw",
                                   "--format=csv,noheader,nounits"], text=True).strip()
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(dict(label=a.label, trials=a.trials, start=t0, total_bytes=TOTAL, pool_bytes=POOL, torch=torch.__version__,
                   torch_cpu_threads=torch.get_num_threads(), smi_after_run="gen,width,sm_mhz,temp_c,power_w = " + smi,
                   method="CUDA events; direct and staged interleaved; random block order, seed 766"),
              open(path.replace(".csv", ".json"), "w"), indent=1)
    print("wrote", path)
    print("variant   block      GB/s median (min-max)   launch ms median")
    for v in ("one", "direct", "staged"):
        for b in sorted({r["block_bytes"] for r in rows if r["variant"] == v}):
            x = [r for r in rows if r["variant"] == v and r["block_bytes"] == b]
            g = [r["gb_s"] for r in x]
            tag = "  <- MHA 16-token block" if b == 1572864 else ""
            print(f"{v:8s} {b:8d}  {st.median(g):6.2f} ({min(g):.2f}-{max(g):.2f})   {st.median(r['launch_ms'] for r in x):7.1f}{tag}")
