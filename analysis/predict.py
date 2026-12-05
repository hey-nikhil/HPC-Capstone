#!/usr/bin/env python3
"""predict.py: first-order calculator from a model's config.json (CPU only).

    python analysis/predict.py
    python analysis/predict.py --B 5.8 --R 9000 --T0 5

Everything here is arithmetic on the config and on the numbers YOU pass in. Defaults come from config.yaml
(values marked "guess" in the help are not measured).
Model:  recompute n tokens = n / R          reload n tokens = T0 + n * s / B
        reload wins when T0 + n*s/B < n/R   i.e. n > n* = T0 / (1/R - s/B)   (needs B > B* = s*R)
"""
import argparse, csv, json, os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../config"))   # config/
from config import CFG

GIB = 2 ** 30


def kv_bytes_per_token(c, dtype_bytes=2):
    """s = bytes of K and V per token over all layers. MHA/GQA/MQA differ only in num_key_value_heads."""
    if "kv_lora_rank" in c:   # MLA: one latent + rope part per token per layer (if the engine caches the latent)
        return c["num_hidden_layers"] * (c["kv_lora_rank"] + c.get("qk_rope_head_dim", 0)) * dtype_bytes
    h = c["num_attention_heads"]
    d = c.get("head_dim") or c["hidden_size"] // h
    return 2 * c["num_hidden_layers"] * c.get("num_key_value_heads", h) * d * dtype_bytes


def params(c):
    """(non-embedding params, embedding params) for a Llama/Qwen2-style dense decoder (no MLA/MoE)."""
    H, L, I, h = c["hidden_size"], c["num_hidden_layers"], c["intermediate_size"], c["num_attention_heads"]
    d = c.get("head_dim") or H // h
    kv = c.get("num_key_value_heads", h)
    per_layer = H * h * d + 2 * H * kv * d + h * d * H + 3 * H * I   # q, k, v, o, gate/up/down (norms, biases ignored)
    emb = c["vocab_size"] * H * (1 if c.get("tie_word_embeddings") else 2)
    return L * per_layer, emb


def predict(c, a):
    s = kv_bytes_per_token(c)
    nonemb, emb = params(c)
    weights = (nonemb + emb) * 2                       # FP16 bytes
    flops_tok = 2 * nonemb                             # prefill FLOPs per token (attention score FLOPs ignored; lm_head skipped)
    R = a.R or a.tflops * 1e12 / flops_tok             # tokens/s
    B = a.B * 1e9                                      # bytes/s
    kv_room = a.util * a.vram_gib * GIB - weights - a.overhead_gib * GIB
    r = dict(
        s_bytes=s, s_kib=s / 1024, weights_gb=weights / 1e9, gflop_per_token=flops_tok / 1e9,
        kv_bytes_per_gflop=s / (flops_tok / 1e9),
        R_tok_s=R, R_is_guess=a.R is None, B_gb_s=a.B, T0_ms=a.T0,
        B_star_gb_s=s * R / 1e9, headroom=B / (s * R),
        decode_ms_per_token=weights / (a.bw * 1e9 * a.bw_eff) * 1e3,   # batch 1, weights read once per token
        pool_tokens=int(kv_room / s), pool_gib=kv_room / GIB,
        max_batch_at_ctx=int(kv_room / (s * a.ctx)), ctx=a.ctx,
    )
    gap = 1 / R - s / B
    r["n_star"] = a.T0 * 1e-3 / gap if gap > 0 else float("inf")      # inf: reload never wins
    return r


def curve(c, a, r):
    rows = []
    for n in [32, 64, 128, 256, 512, 1024, 2048, 4096]:
        rec, rel = n / r["R_tok_s"] * 1e3, a.T0 + n * r["s_bytes"] / (a.B * 1e9) * 1e3
        rows.append(dict(n=n, recompute_ms=round(rec, 3), reload_ms=round(rel, 3), speedup=round(rec / rel, 2)))
    return rows


def breakeven(path, s, B, T0s):
    """Measured recompute medians (reload_probe CSV) vs predicted reload = T0 + n*s/B, per n and T0.
    n*_curve = first n where reload < recompute, linearly interpolated between measured n (None if never)."""
    import statistics as st
    d = {}
    for r in csv.DictReader(open(path)):
        if r["variant"] == "recompute": d.setdefault(int(r["n"]), []).append(float(r["ms"]))
    pts = sorted((n, st.median(v)) for n, v in d.items())
    rows = []
    for T0 in T0s:
        gap = [(n, rec - (T0 + n * s / (B * 1e9) * 1e3)) for n, rec in pts]   # > 0: reload wins
        nstar = None
        for (n0, g0), (n1, g1) in zip(gap, gap[1:]):
            if g0 <= 0 < g1: nstar = round(n0 + (n1 - n0) * (-g0) / (g1 - g0), 1); break
        if gap[0][1] > 0: nstar = f"<{pts[0][0]}"
        for (n, rec), (_, g) in zip(pts, gap):
            rel = rec - g
            rows.append(dict(T0_ms=T0, n=n, recompute_ms_measured=round(rec, 3), reload_ms_predicted=round(rel, 3),
                             speedup=round(rec / rel, 2), n_star_curve=nstar))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CFG["model"]["config"])
    ap.add_argument("--tag", default=CFG["tag"])
    ap.add_argument("--B", type=float, default=CFG["predict"]["B_gb_s"], help="reload GB/s")
    ap.add_argument("--R", type=float, default=CFG["predict"]["R_tok_s"], help="prefill tokens/s (default: --tflops / FLOPs per token)")
    ap.add_argument("--tflops", type=float, default=7.5, help="effective TFLOPS (guess; canary_gemm measured the ceiling)")
    ap.add_argument("--T0", type=float, default=CFG["predict"]["T0_single_ms"], help="fixed reload cost in ms (guess; try 1, 5, 20)")
    ap.add_argument("--vram-gib", type=float, default=CFG["machine"]["vram_gib"])
    ap.add_argument("--util", type=float, default=0.80, help="vLLM --gpu-memory-utilization")
    ap.add_argument("--overhead-gib", type=float, default=CFG["predict"]["overhead_central_gib"], help="activations + CUDA context + graphs (guess)")
    ap.add_argument("--bw", type=float, default=CFG["machine"]["mem_bw_gb_s"], help="GPU memory GB/s")
    ap.add_argument("--bw-eff", type=float, default=1.0, help="achievable fraction of --bw (guess)")
    ap.add_argument("--ctx", type=int, default=2048, help="context for max-batch")
    ap.add_argument("--recompute-csv", help="reload_probe's reload.csv: also write predictions/breakeven.csv for each predict.T0_ms")
    a = ap.parse_args()
    c = json.load(open(a.config))
    r = predict(c, a)
    for k, v in r.items():
        print(f"{k:22s} {v:.4g}" if isinstance(v, float) else f"{k:22s} {v}")
    rows = curve(c, a, r)
    os.makedirs(f"results/{a.tag}", exist_ok=True)
    out = f"results/{a.tag}/prediction_{a.tag}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    print("wrote", out)
    if a.recompute_csv:
        rows = breakeven(a.recompute_csv, r["s_bytes"], a.B, [float(t) for t in CFG["predict"]["T0_ms"]])
        for T0 in map(float, CFG["predict"]["T0_ms"]):
            gap = 1 / r["R_tok_s"] - r["s_bytes"] / (a.B * 1e9)
            print(f"T0 {T0:4.0f} ms: n* linear {T0 * 1e-3 / gap:6.1f} tokens, n* measured curve",
                  next(x["n_star_curve"] for x in rows if x["T0_ms"] == T0))
        os.makedirs(f"results/{a.tag}/predictions", exist_ok=True)
        out = f"results/{a.tag}/predictions/breakeven.csv"
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print("wrote", out)
