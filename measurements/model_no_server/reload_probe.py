#!/usr/bin/env python3
"""reload_probe.py: standalone probe, reload vs recompute of a real KV cache, no server.

    python measurements/model_no_server/reload_probe.py reload      # recompute + reload variants, n = 128..4096
    python measurements/model_no_server/reload_probe.py overlap     # layer-by-layer reload on a 2nd stream while decode runs
    python measurements/model_no_server/reload_probe.py fit         # reload_ms = T0 + bytes/B per variant (CPU only, reads reload.csv)

Each function runs alone. Output: results/<tag>/<folders.reload_probe>/{reload,overlap,fit}.csv (+ .json manifest).
Recompute n tokens = one prefill (CUDA graph, as an engine would run it). Reload = copy the n tokens of KV
(n*s bytes) from host memory into a preallocated GPU buffer (vLLM also has a fixed pool, so allocation is not
timed). The KV is the real one from the prefill, laid out [layer, K|V, heads, n, head_dim]; after every variant the
GPU buffer must equal the original bit for bit, so a reload can stand in for the recompute.
Variants: pinned_contig / pageable_contig = one copy; pinned_layer = one copy per layer (K and V together);
pinned_blkT = copies of T tokens (T*s bytes; 16 tokens = vLLM's default block). T0 here is the copy path only;
an engine adds its own bookkeeping, which the vLLM runs (run_all.sh reload) measure.
"""
import argparse, csv, json, os, statistics as st, subprocess, sys, time
import torch
from transformers import AutoModelForCausalLM, StaticCache

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../config"))   # config/
from config import CFG, MODEL
from prefill_decode import costs, graphed, smi, timed

NS = CFG["hardware"]["prefix_lengths"]
BLOCKS = CFG["hardware"]["reload_blocks"]
WARMUP = 3
DEC_CTX, DEC_STEPS = 512, 20          # overlap: batch-1 decode at context 512, 20 steps per trial


def prefill_kv(m, n, g):
    """Run a prefill of n random tokens; return the recompute fn (CUDA graph) and the KV as one GPU tensor."""
    ids = torch.randint(0, min(150000, m.config.vocab_size), (1, n), generator=g).cuda()
    cache = m(ids, logits_to_keep=1).past_key_values
    kv = torch.stack([torch.stack([l.keys[0], l.values[0]]) for l in cache.layers])   # [L, 2, heads, n, head_dim]
    return graphed(lambda: m(ids, logits_to_keep=1)), kv


def copies(dst, src, chunk):
    """Copy flat src into flat dst in pieces of `chunk` bytes (each piece is one cudaMemcpyAsync)."""
    d, s = dst.view(-1), src.view(-1)
    for i in range(0, s.numel(), chunk):
        d[i:i + chunk].copy_(s[i:i + chunk], non_blocking=True)


def reload(m, k, g, a):
    rows = []
    for n in NS:
        recompute, kv = prefill_kv(m, n, g)
        nbytes = kv.numel() * kv.element_size()                         # = n * s
        pinned = torch.empty(kv.shape, dtype=kv.dtype, pin_memory=True); pinned.copy_(kv)
        pageable = kv.cpu()
        dst = torch.empty_like(kv)
        bview = lambda t: t.view(torch.uint8)                            # chunk sizes below are in bytes
        variants = {"recompute": recompute,
                    "pinned_contig": lambda: copies(bview(dst), bview(pinned), nbytes),
                    "pageable_contig": lambda: copies(bview(dst), bview(pageable), nbytes),
                    "pinned_layer": lambda: copies(bview(dst), bview(pinned), nbytes // kv.shape[0])}
        for t in BLOCKS:
            if t <= n:
                variants[f"pinned_blk{t}"] = (lambda c: lambda: copies(bview(dst), bview(pinned), c))(t * k["s"])
        for name, fn in variants.items():
            for _ in range(WARMUP): fn()
            if name != "recompute":
                dst.zero_(); fn(); torch.cuda.synchronize()
                assert torch.equal(dst, kv), f"{name} n={n}: reloaded KV differs"
            for tr in range(a.trials):
                ms = timed(fn)
                rows.append(dict(n=n, variant=name, trial=tr, ms=ms, bytes=nbytes, gb_s=nbytes / ms / 1e6,
                                 copies=1 if name in ("recompute", "pinned_contig", "pageable_contig") else
                                 kv.shape[0] if name == "pinned_layer" else -(-n // int(name[10:]))))
            print(f"n={n:5d} {name:16s} {st.median(r['ms'] for r in rows[-a.trials:]):8.3f} ms", flush=True)
        del recompute, kv, pinned, pageable, dst; torch.cuda.empty_cache()
    return rows


def overlap(m, k, g, a):
    """Decode (default stream) and a layer-by-layer pinned reload (side stream) alone, then together."""
    cache = StaticCache(config=m.config, max_cache_len=DEC_CTX + DEC_STEPS)
    m(torch.randint(0, min(150000, m.config.vocab_size), (1, DEC_CTX), generator=g).cuda(), past_key_values=cache,
      cache_position=torch.arange(DEC_CTX, device="cuda"), logits_to_keep=1)
    tok, pos = torch.randint(0, min(150000, m.config.vocab_size), (1, 1), generator=g).cuda(), torch.tensor([DEC_CTX], device="cuda")
    rewind = lambda: [l.cumulative_length.fill_(DEC_CTX) for l in cache.layers]   # see prefill_decode.py decode()
    rewind(); step = graphed(lambda: m(tok, past_key_values=cache, cache_position=pos))
    def decode():
        for _ in range(DEC_STEPS): step()
    cs = torch.cuda.Stream()
    rows = []
    for n in NS:
        _, kv = prefill_kv(m, n, g)
        nbytes = kv.numel() * kv.element_size()
        pinned = torch.empty(kv.shape, dtype=kv.dtype, pin_memory=True); pinned.copy_(kv)
        dst = torch.empty_like(kv)
        load = lambda: copies(dst.view(torch.uint8), pinned.view(torch.uint8), nbytes // kv.shape[0])
        for tr in range(-1, a.trials):                                     # tr = -1 is the warm-up
            rewind(); dec_alone = timed(decode)
            with torch.cuda.stream(cs): load_alone = timed(load)              # events recorded on cs
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            rewind(); torch.cuda.synchronize()
            ev[0].record(); decode(); ev[1].record()                        # queue decode first, then the copies
            with torch.cuda.stream(cs):
                ev[2].record(); load(); ev[3].record()
            torch.cuda.synchronize()
            assert torch.equal(dst, kv)
            if tr >= 0:
                rows.append(dict(n=n, trial=tr, bytes=nbytes, decode_alone_ms_per_step=dec_alone / DEC_STEPS,
                                 decode_with_reload_ms_per_step=ev[0].elapsed_time(ev[1]) / DEC_STEPS,
                                 reload_alone_ms=load_alone, reload_with_decode_ms=ev[2].elapsed_time(ev[3])))
        r = rows[-a.trials:]
        print(f"n={n:5d} decode {st.median(x['decode_alone_ms_per_step'] for x in r):.2f} -> {st.median(x['decode_with_reload_ms_per_step'] for x in r):.2f} ms/step"
              f" | reload {st.median(x['reload_alone_ms'] for x in r):.2f} -> {st.median(x['reload_with_decode_ms'] for x in r):.2f} ms", flush=True)
        del kv, pinned, dst; torch.cuda.empty_cache()
    return rows


def fit(path):
    """Least squares on per-n medians: ms = T0 + bytes/B. Residual = measured - fitted (ms)."""
    d = {}
    for r in csv.DictReader(open(path)):
        d.setdefault(r["variant"], {}).setdefault(int(r["bytes"]), []).append(float(r["ms"]))
    rows = []
    for v, by in d.items():
        if v == "recompute" or len(by) < 3: continue
        x = sorted(by); y = [st.median(by[b]) for b in x]
        slope, t0 = st.linear_regression(x, y)
        rows.append(dict(variant=v, T0_ms=t0, B_gb_s=1 / slope / 1e6, points=len(x),
                         max_abs_resid_ms=max(abs(yi - (t0 + slope * xi)) for xi, yi in zip(x, y))))
        print(f"{v:16s} T0 {t0:7.3f} ms  B {rows[-1]['B_gb_s']:5.2f} GB/s  max|resid| {rows[-1]['max_abs_resid_ms']:.3f} ms")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["reload", "overlap", "fit"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--config", default=CFG["model"]["config"])
    ap.add_argument("--tag", default=CFG["tag"])
    ap.add_argument("--trials", type=int, default=CFG["hardware"]["trials"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = f"results/{a.tag}/{CFG['folders']['reload_probe']}"; os.makedirs(out, exist_ok=True)
    path = f"{out}/{a.cmd}.csv"
    if os.path.exists(path) and not a.force:
        raise SystemExit(f"{path} exists (use --force)")
    t0 = time.strftime("%Y-%m-%dT%H:%M:%S")
    if a.cmd == "fit":
        rows = fit(f"{out}/reload.csv")
    else:
        m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16).cuda().eval()
        k = costs(json.load(open(a.config)))
        g = torch.Generator().manual_seed(766)
        with torch.inference_mode():
            rows = (reload if a.cmd == "reload" else overlap)(m, k, g, a)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    man = dict(cmd=a.cmd, tag=a.tag, model=a.model, config=a.config, trials=a.trials, warmup=WARMUP, start=t0, ns=NS)
    if a.cmd != "fit":
        man.update(blocks_tokens=BLOCKS, decode_ctx=DEC_CTX, decode_steps=DEC_STEPS, s_bytes=k["s"], torch=torch.__version__,
                   gpu=torch.cuda.get_device_name(0), peak_alloc_mib=torch.cuda.max_memory_allocated() / 2 ** 20,
                   smi_after_run="gen,width,sm_mhz,temp_c,power_w = " + smi("pcie.link.gen.current,pcie.link.width.current,clocks.sm,temperature.gpu,power.draw"))
    json.dump(man, open(path.replace(".csv", ".json"), "w"), indent=1)
    print("wrote", path)
