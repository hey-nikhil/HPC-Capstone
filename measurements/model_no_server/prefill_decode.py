#!/usr/bin/env python3
"""prefill_decode.py: recompute rate R(n) (prefill) and decode step time vs batch, HF transformers, timed with CUDA events.

    python measurements/model_no_server/prefill_decode.py prefill --label idle      # n = 128..4096, batch 1
    python measurements/model_no_server/prefill_decode.py decode  --label idle      # batch 1..32 at context 512 and 2048, stop at OOM

Each function runs alone. Output: results/<tag>/<folders.prefill_decode>/<cmd>_<label>.csv (--model, --config, --tag; defaults from config.yaml) (+ .json manifest). Skips if the CSV exists (--force to redo).
Why: R is the recompute side of the break-even (recompute n tokens = n / R). Decode step time gives TPOT and the
memory-bound roofline point. Each row carries analytic FLOPs and bytes so the roofline figure needs no extra run.
Choices (say them in the viva):
  - fp16 weights and KV (s = 96 KiB/token for this model); attention = PyTorch sdpa (transformers default).
  - prompt = random token ids (seed 766): prefill time does not depend on which tokens, only how many.
  - prefill keeps logits for the last token only (logits_to_keep=1), as a serving engine does; full logits at
    n = 4096 would be 4096 x 151936 values (1.2 GB) and are not part of "recompute the KV".
  - decode uses a StaticCache of context+STEPS slots, so a step does not copy the cache (DynamicCache concatenates
    on every step). A trial times STEPS steps at context c..c+STEPS-1 (under 2% more KV than c at c = 512); the
    slot counter is rewound to c between trials.
"""
import argparse, csv, json, os, statistics as st, subprocess, sys, time
import torch
from transformers import AutoModelForCausalLM, StaticCache

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../config"))   # config/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../analysis"))   # analysis/
from config import CFG, MODEL
from predict import kv_bytes_per_token, params

NS = CFG["hardware"]["prefix_lengths"]
BATCHES = CFG["hardware"]["decode_batches"]
CONTEXTS = CFG["hardware"]["decode_contexts"]
WARMUP, STEPS = 3, 10                     # decode: each trial times STEPS back-to-back steps


def smi(fields):
    return subprocess.check_output(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits", "-i", "0"], text=True).strip()


def timed(fn, iters=1):
    """Run fn() iters times between two CUDA events; return ms per call."""
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(); a.record()
    for _ in range(iters):
        fn()
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b) / iters


def graphed(fn):
    """--graph: record fn's kernels once into a CUDA graph; replay() then launches all of them with one CPU call.
    Removes the per-kernel launch and Python cost (eager: ~900 launches per forward, CPU-bound). Shapes and
    tensor addresses must not change between replays, which holds here (fixed n or batch, StaticCache)."""
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):                   # PyTorch's recipe: warm up on a side stream before capture
        for _ in range(3): fn()
    torch.cuda.current_stream().wait_stream(s)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        fn()
    return gr.replay


def costs(c):
    """Analytic per-token pieces from the config: matmul FLOPs, attention FLOPs factor, weight bytes, KV bytes."""
    nonemb, emb = params(c)
    H, L, V = c["hidden_size"], c["num_hidden_layers"], c["vocab_size"]
    return dict(lin=2 * nonemb, head=2 * H * V, att=2 * H * L, weights=(nonemb + emb) * 2, s=kv_bytes_per_token(c))


def prefill(m, k, g, a):
    """One forward of n tokens (batch 1). FLOPs = 2*P*n (linear layers) + 2*H*L*n^2 (causal QK^T and PV) + lm_head once.
    Bytes = weights read once + KV written (activations ignored, so the intensity is an upper bound)."""
    rows = []
    for n in NS:
        ids = torch.randint(0, min(150000, m.config.vocab_size), (1, n), generator=g).cuda()
        fn = lambda: m(ids, logits_to_keep=1)
        if a.graph: fn = graphed(fn)
        for _ in range(WARMUP): fn()
        flop = k["lin"] * n + k["att"] * n * n + k["head"]
        byts = k["weights"] + n * k["s"]
        for t in range(a.trials):
            ms = timed(fn)
            rows.append(dict(n=n, trial=t, ms=ms, tok_s=n / ms * 1e3, gflop=flop / 1e9, gflop_s=flop / ms / 1e6,
                             gbytes=byts / 1e9, ai_flop_per_byte=flop / byts))
        print(f"prefill n={n:5d}  {st.median(r['ms'] for r in rows[-a.trials:]):8.2f} ms", flush=True)
    return rows


def decode(m, k, g, a):
    """One decode step (1 new token per sequence) for batch b at context c. FLOPs = b*(2*P + lm_head) + 2*b*c*H*L*2
    (QK^T and PV over c keys). Bytes = weights + embedding/lm_head (tied, read once) + KV read b*c*s."""
    rows = []
    for c in CONTEXTS:
        for b in BATCHES:
            try:
                cache = StaticCache(config=m.config, max_cache_len=c + STEPS)
                m(torch.randint(0, min(150000, m.config.vocab_size), (b, c), generator=g).cuda(), past_key_values=cache,
                  cache_position=torch.arange(c, device="cuda"), logits_to_keep=1)          # fill the cache once
                tok, pos = torch.randint(0, min(150000, m.config.vocab_size), (b, 1), generator=g).cuda(), torch.tensor([c], device="cuda")
                fn = lambda: m(tok, past_key_values=cache, cache_position=pos)
                def rewind():   # transformers 5.22 StaticLayer appends at its own counter and ignores cache_position
                    for layer in cache.layers: layer.cumulative_length.fill_(c)
                rewind()
                if a.graph: fn = graphed(fn)                                            # the counter add_ is captured too
                for _ in range(WARMUP): fn()
                flop = b * (k["lin"] + k["head"]) + 2 * b * c * k["att"]
                byts = k["weights"] + b * c * k["s"]
                # The Windows (WDDM) driver does not raise OOM: it silently backs allocations with host RAM over PCIe.
                # So flag a point whose PyTorch-reserved memory exceeds what was free on the GPU before we started.
                reserved = torch.cuda.memory_reserved()
                spilled = reserved > a.free0
                for t in range(a.trials):
                    rewind()                                                            # outside the timed region
                    ms = timed(fn, STEPS)
                    rows.append(dict(context=c, batch=b, trial=t, ms_per_step=ms, tok_s=b / ms * 1e3, gflop=flop / 1e9,
                                     gflop_s=flop / ms / 1e6, gbytes=byts / 1e9, gb_s=byts / ms / 1e6, ai_flop_per_byte=flop / byts,
                                     reserved_mib=reserved / 2 ** 20, spilled=spilled))
                print(f"decode c={c:5d} b={b:3d}  {st.median(r['ms_per_step'] for r in rows[-a.trials:]):7.2f} ms/step"
                      f"  reserved {reserved / 2 ** 20:.0f} MiB{'  SPILLED' if spilled else ''}", flush=True)
            except torch.cuda.OutOfMemoryError:
                print(f"decode c={c} b={b}: OOM, stop this context", flush=True)
                rows.append(dict(context=c, batch=b, trial="OOM"))
                break
            finally:
                cache = None; torch.cuda.empty_cache()
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prefill", "decode"])
    ap.add_argument("--label", default="idle")
    ap.add_argument("--trials", type=int, default=CFG["hardware"]["trials"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--graph", action="store_true", help="replay each forward/step as a CUDA graph (use --label graph)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--config", default=CFG["model"]["config"], help="the model's config.json (for FLOPs, bytes, s)")
    ap.add_argument("--tag", default=CFG["tag"], help="results go to results/<tag>/<folders.prefill_decode>/")
    a = ap.parse_args()
    out = f"results/{a.tag}/{CFG['folders']['prefill_decode']}"; os.makedirs(out, exist_ok=True)
    path = f"{out}/{a.cmd}_{a.label}.csv"
    if os.path.exists(path) and not a.force:
        raise SystemExit(f"{path} exists (use --force)")
    t0 = time.strftime("%Y-%m-%dT%H:%M:%S")
    a.free0 = torch.cuda.mem_get_info()[0]                    # GPU bytes free before the model loads (spill check)
    m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16).cuda().eval()
    k = costs(json.load(open(a.config)))
    g = torch.Generator().manual_seed(766)
    with torch.inference_mode():
        rows = (prefill if a.cmd == "prefill" else decode)(m, k, g, a)
    with open(path, "w", newline="") as f:                     # an OOM row has fewer fields; the rest stay empty
        w = csv.DictWriter(f, fieldnames=list(max(rows, key=len))); w.writeheader(); w.writerows(rows)
    json.dump(dict(cmd=a.cmd, label=a.label, cuda_graph=a.graph, trials=a.trials, warmup=WARMUP, decode_steps_per_trial=STEPS, start=t0,
                   model=a.model, config=a.config, tag=a.tag, gpu_free_at_start_mib=a.free0 / 2 ** 20, dtype="float16", attn=m.config._attn_implementation, torch=torch.__version__,
                   transformers=__import__("transformers").__version__, gpu=torch.cuda.get_device_name(0),
                   peak_alloc_mib=torch.cuda.max_memory_allocated() / 2 ** 20, costs=k,
                   smi_after_run="gen,width,sm_mhz,temp_c,power_w = " + smi("pcie.link.gen.current,pcie.link.width.current,clocks.sm,temperature.gpu,power.draw"),
                   method="CUDA events around one forward (prefill) or STEPS back-to-back decode steps; warm-ups discarded"),
              open(path.replace(".csv", ".json"), "w"), indent=1)
    print("wrote", path)
