#!/usr/bin/env python3
"""hf_baseline.py: baseline, plain HF generate(), batch 1, greedy, fixed KV-Bench `smoke` prompts.

    python measurements/model_no_server/hf_baseline.py run         # timed: TTFT, TPOT, tokens/s, peak memory -> results/<tag>/<folders.hf_baseline>/hf_baseline.csv
    python measurements/model_no_server/hf_baseline.py profile     # one prompt under the PyTorch profiler -> results/<tag>/profiles/b0_*
    nsys profile -t cuda,nvtx,osrt -o results/<tag>/profiles/b0_nsys python measurements/model_no_server/hf_baseline.py profile --no-torch-prof

Timing: a streamer gets each new token as a CPU tensor (so the GPU has finished it); its arrival time is the token time.
TTFT = first new token - start of generate(); TPOT = (last - first new token) / (tokens - 1). Output length is fixed
(min_new_tokens = max_new_tokens = the trace's max_tokens, KV-Bench rule), greedy. No profiler during the timed run.
The baseline is deliberately the plain default: DynamicCache, eager kernels, no CUDA graphs (prefill_decode.py --graph shows the gap).
"""
import argparse, csv, json, os, statistics as st, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.streamers import BaseStreamer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../config"))   # config/
from config import CFG, MODEL, path as cfg_path
from prefill_decode import smi


class Clock(BaseStreamer):
    """Records the wall time of every put(); the first put is the prompt, the rest are new tokens.
    With nvtx=True it also marks the prefill (start -> first token) and decode (first -> last token) ranges."""
    def __init__(self, nvtx=False): self.t, self.nvtx = [], nvtx
    def put(self, value):
        self.t.append(time.perf_counter())
        if self.nvtx and len(self.t) == 2:
            torch.cuda.nvtx.range_pop(); torch.cuda.nvtx.range_push("decode")
    def end(self):
        if self.nvtx: torch.cuda.nvtx.range_pop()


def generate(m, ids, n_out, nvtx=False):
    clk = Clock(nvtx)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    if nvtx: torch.cuda.nvtx.range_push("prefill")
    out = m.generate(ids, max_new_tokens=n_out, min_new_tokens=n_out, do_sample=False, streamer=clk, pad_token_id=0)
    torch.cuda.synchronize(); t1 = time.perf_counter()
    tok = clk.t[1:]                                                   # new-token times
    return dict(ttft_ms=(tok[0] - t0) * 1e3, tpot_ms=(tok[-1] - tok[0]) / (len(tok) - 1) * 1e3,
                e2e_ms=(t1 - t0) * 1e3, new_tokens=out.shape[1] - ids.shape[1])


def run(m, reqs, ids, a):
    for i in range(2): generate(m, ids[i], reqs[i]["max_tokens"])     # warm-up (allocator, kernels), not recorded
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for rep in range(a.repeats):
        for r, x in zip(reqs, ids):
            g = generate(m, x, r["max_tokens"])
            rows.append(dict(req_id=r["req_id"], repeat=rep, prompt_tokens=x.shape[1], **g,
                             tok_s=g["new_tokens"] / g["e2e_ms"] * 1e3))
        print(f"repeat {rep}: TTFT median {st.median(x['ttft_ms'] for x in rows[-len(reqs):]):.1f} ms, "
              f"TPOT median {st.median(x['tpot_ms'] for x in rows[-len(reqs):]):.1f} ms", flush=True)
    return rows


def profile(m, reqs, ids, a):
    """One warm generate, then one under the PyTorch profiler (skip with --no-torch-prof when nsys is the profiler)."""
    generate(m, ids[0], reqs[0]["max_tokens"])
    if a.no_torch_prof:
        generate(m, ids[0], reqs[0]["max_tokens"], nvtx=True); return []
    from torch.profiler import profile as prof, ProfilerActivity
    with prof(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as p:
        generate(m, ids[0], reqs[0]["max_tokens"], nvtx=True)
    out = f"results/{a.tag}/profiles"
    p.export_chrome_trace(f"{out}/b0_torch_trace.json")
    with open(f"{out}/b0_ops.txt", "w") as f:
        f.write(p.key_averages().table(sort_by="cuda_time_total", row_limit=25))
    # GPU kernel time by kind: GEMM/GEMV (all linear layers incl. lm_head; decode uses GEMV) / attention / everything else (elementwise, norms, copies)
    kinds = {}
    for e in p.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            n = e.name.lower()
            k = "attention" if any(s in n for s in ("flash", "fmha", "attention", "attn")) else \
                "gemm_gemv" if any(s in n for s in ("gemm", "gemv", "cutlass", "xmma", "cublas")) else "other"   # flash kernels contain "cutlass": test attention first
            kinds[k] = kinds.get(k, 0) + e.device_time
    cpu_ms = sum(e.self_cpu_time_total for e in p.key_averages()) / 1e3
    launches = sum(e.count for e in p.key_averages() if e.key in ("cudaLaunchKernel", "cuLaunchKernelEx", "cudaLaunchKernelExC"))
    rows = [dict(kind=f"gpu_{k}", value=v / 1e3, unit="ms") for k, v in sorted(kinds.items())]
    rows += [dict(kind="cpu_self_total", value=cpu_ms, unit="ms (inflated by the profiler)"),
             dict(kind="kernel_launch_calls", value=launches, unit="count")]
    for r in rows: print(r)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "profile"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--tag", default=CFG["tag"])
    ap.add_argument("--trace", default=cfg_path(CFG["paths"]["data"]) + "/v1/smoke.jsonl")
    ap.add_argument("--repeats", type=int, default=CFG["hardware"]["hf_repeats"])
    ap.add_argument("--no-torch-prof", action="store_true", help="profile mode without the PyTorch profiler (for nsys)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    sub = CFG["folders"]["hf_baseline"] if a.cmd == "run" else "profiles"
    os.makedirs(f"results/{a.tag}/{sub}", exist_ok=True)
    path = f"results/{a.tag}/{sub}/hf_baseline.csv" if a.cmd == "run" else f"results/{a.tag}/profiles/hf_baseline_kernel_kinds.csv"
    if os.path.exists(path) and not a.force and not a.no_torch_prof:
        raise SystemExit(f"{path} exists (use --force)")
    t0 = time.strftime("%Y-%m-%dT%H:%M:%S")
    tok = AutoTokenizer.from_pretrained(a.model)
    m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16).cuda().eval()
    reqs = [json.loads(l) for l in open(a.trace)]
    ids = [tok(r["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"].cuda() for r in reqs]
    with torch.inference_mode():
        rows = (run if a.cmd == "run" else profile)(m, reqs, ids, a)
    if not rows: sys.exit(0)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    fp = json.load(open(os.path.join(os.path.dirname(a.trace), "manifest.json"))).get("fingerprint")
    json.dump(dict(cmd=a.cmd, tag=a.tag, model=a.model, dtype="float16", trace=a.trace, dataset_fingerprint=fp,
                   repeats=a.repeats, warmup_prompts=2, decoding="greedy, min_new_tokens = max_new_tokens",
                   cache="DynamicCache (HF default), eager, no CUDA graphs", start=t0, torch=torch.__version__,
                   transformers=__import__("transformers").__version__, gpu=torch.cuda.get_device_name(0),
                   peak_alloc_mib=torch.cuda.max_memory_allocated() / 2 ** 20,
                   smi_after_run="gen,width,sm_mhz,temp_c,power_w = " + smi("pcie.link.gen.current,pcie.link.width.current,clocks.sm,temperature.gpu,power.draw")),
              open(path.replace(".csv", ".json"), "w"), indent=1)
    print("wrote", path)
