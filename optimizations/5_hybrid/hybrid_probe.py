#!/usr/bin/env python3
"""hybrid_probe.py: hybrid reload. Recompute the first m prefix tokens on the GPU while the other n-m tokens' KV are copied in.

Same harness and layer graphs as pipeline_probe.py (Req). Per request: cached prefix of n tokens, 
ew` uncached tokens.
  hybrid(m): copy stream loads tokens [m, n) of every layer (one event per layer) from t=0; the compute stream first
             recomputes tokens [0, m) (a prefill of m tokens, writing K/V into the same buffers), then runs the suffix
             layer by layer, each layer waiting for its own copy event.
  m = 0 is the per-layer pipeline (optimizations/4_pipeline, reload everything); m = n recomputes the whole prefix (no copy at all).
  front_only(m): the recompute of m tokens alone = R(m), a primitive used in the prediction.

    python optimizations/5_hybrid/hybrid_probe.py primitives   # R(m) for a grid of m (writes results/<tag>/hybrid/primitives.csv)
    python optimizations/5_hybrid/hybrid_probe.py sweep        # hybrid(m) over a grid of m per (n, new) (writes hybrid.csv)
"""
import argparse, csv, json, os, statistics as st, time
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../config"))   # config/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../optimizations/4_pipeline"))   # optimizations/4_pipeline/
from config import CFG, MODEL
from pipeline_probe import Req

POINTS = [(1024, 64), (1024, 170), (2048, 64), (2048, 170), (3072, 64), (3072, 170), (3072, 512)]
FRACS = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0]
R_GRID = [64, 128, 256, 512, 1024, 2048, 3072]


class Front:
    """24 layer graphs that prefill tokens [0, m) of the request, writing K/V into req.bufs[i][:, :m]."""

    def __init__(self, req, m):
        mod = req.m; self.req, self.m = req, m
        cfg = mod.config; dev = "cuda"
        emb = mod.model.embed_tokens(req.ids[:, :m])
        self.cos, self.sin = mod.model.rotary_emb(emb, torch.arange(m, device=dev)[None])
        self.mask = torch.arange(m, device=dev)[None, :] <= torch.arange(m, device=dev)[:, None]
        self.hs = [emb[0].clone()] + [torch.empty_like(emb[0]) for _ in range(req.L)]
        self.graphs = []
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                for i in range(req.L): self.layer(i)
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        pool = torch.cuda.graph_pool_handle()          # one pool for all 24 graphs: they replay in sequence, so they can share scratch memory
        for i in range(req.L):                         # (24 private pools at m = 3072 needed ~2.4 GB and made the driver spill to host RAM)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr, pool=pool): self.layer(i)
            self.graphs.append(gr)
        torch.cuda.synchronize()

    def layer(self, i):
        r, m = self.req, self.m
        H, D = r.H, r.D
        lyr = r.m.model.layers[i]; a = lyr.self_attn; buf = r.bufs[i]
        h = self.hs[i]
        x = lyr.input_layernorm(h)
        q = a.q_proj(x).view(1, m, H, D).transpose(1, 2)
        k = a.k_proj(x).view(1, m, H, D).transpose(1, 2)
        v = a.v_proj(x).view(1, m, H, D).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, self.cos, self.sin)
        buf[0, :m].copy_(k[0].transpose(0, 1)); buf[1, :m].copy_(v[0].transpose(0, 1))
        K = buf[0, :m].permute(1, 0, 2)[None]; V = buf[1, :m].permute(1, 0, 2)[None]
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):                   # fail loudly if flash is not usable (the math path is 10x slower)
            o = F.scaled_dot_product_attention(q, K, V, is_causal=True)
        h = h + a.o_proj(o.transpose(1, 2).reshape(m, H * D))
        h = h + lyr.mlp(lyr.post_attention_layernorm(h))
        self.hs[i + 1].copy_(h)


def run_hybrid(r, front, m, only_front=False):
    """GPU ms from first enqueue to last kernel. front is the Front for this m (None when m == 0)."""
    cs = Req.copy_stream; main = torch.cuda.current_stream()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record(main)
    ready = []
    if not only_front and m < r.n:
        cs.wait_event(e0)
        with torch.cuda.stream(cs):
            for i in range(r.L):
                for kv in (0, 1): r.bufs[i][kv, m:r.n].copy_(r.host[i, kv, m:], non_blocking=True)
                ev = torch.cuda.Event(); ev.record(cs); ready.append(ev)
    if front is not None:
        for g in front.graphs: g.replay()
    if not only_front:
        for i in range(r.L):
            if ready: main.wait_event(ready[i])
            r.graphs[i].replay()
        r.graphs[r.L].replay()
    e1.record(main); torch.cuda.synchronize()
    return e0.elapsed_time(e1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["primitives", "sweep", "overlap"])
    ap.add_argument("--trials", type=int, default=15)
    ap.add_argument("--tag", default=CFG["tag"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--grid", type=int, nargs="*", help="m values for primitives (default R_GRID); output goes to primitives_<label>.csv")
    ap.add_argument("--label", default="")
    ap.add_argument("--ms", type=int, nargs="*", help="sweep: absolute m values instead of fractions of n (m = 0 always included)")
    ap.add_argument("--points", nargs="*", help="sweep: n:new pairs instead of POINTS")
    a = ap.parse_args()
    out = f"results/{a.tag}/hybrid"; os.makedirs(out, exist_ok=True)
    path = f"{out}/{ {'primitives': 'primitives' + ('_' + a.label if a.label else ''), 'sweep': 'hybrid' + ('_' + a.label if a.label else ''), 'overlap': 'overlap'}[a.cmd] }.csv"
    if os.path.exists(path) and not a.force: raise SystemExit(f"{path} exists (use --force)")
    m_ = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).cuda().eval()
    Req.copy_stream = torch.cuda.Stream()
    g = torch.Generator().manual_seed(766)
    rows, checks = [], []
    with torch.inference_mode():
        if a.cmd == "primitives":
            r = Req(m_, 128, 16, g)                         # only for the shared ids/bufs plumbing; bufs resized below
            for m in (a.grid or R_GRID):
                r = Req(m_, m, 16, g)                       # n = m so bufs hold m prefix tokens; suffix of 16 unused
                fr = Front(r, m)
                for _ in range(3): run_hybrid(r, fr, m, only_front=True)
                ts = [run_hybrid(r, fr, m, only_front=True) for _ in range(a.trials)]
                rows += [dict(m=m, trial=t, R_ms=x) for t, x in enumerate(ts)]
                print(f"R(m={m:5d}) p50 {st.median(ts):7.2f} ms  ({st.median(ts) / m * 1e3:.1f} us/token)", flush=True)
                del r, fr; torch.cuda.empty_cache()
        elif a.cmd == "overlap":
            # Does a copy running at the same time slow the recompute of the front m tokens? (profiling the mid-m excess of the sweep)
            cs = Req.copy_stream
            for n, new in [(3072, 170), (2048, 170)]:
                r = Req(m_, n, new, g)
                for m in [160, 304, 608, 928]:
                    if m >= n: continue
                    fr = Front(r, m); main = torch.cuda.current_stream()
                    def timed(copy):
                        e0, e1, c0, c1 = (torch.cuda.Event(enable_timing=True) for _ in range(4))
                        e0.record(main)
                        if copy:
                            cs.wait_event(e0)
                            with torch.cuda.stream(cs):
                                c0.record(cs)
                                for i in range(r.L):
                                    for kv in (0, 1): r.bufs[i][kv, m:n].copy_(r.host[i, kv, m:], non_blocking=True)
                                c1.record(cs)
                        for gr in fr.graphs: gr.replay()
                        e1.record(main); torch.cuda.synchronize()
                        return e0.elapsed_time(e1), (c0.elapsed_time(c1) if copy else float("nan"))
                    for _ in range(3): timed(False); timed(True)
                    alone = [timed(False)[0] for _ in range(a.trials)]
                    both = [timed(True) for _ in range(a.trials)]
                    copy_alone = []
                    for _ in range(a.trials):
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        e0.record(cs)
                        with torch.cuda.stream(cs):
                            for i in range(r.L):
                                for kv in (0, 1): r.bufs[i][kv, m:n].copy_(r.host[i, kv, m:], non_blocking=True)
                        e1.record(cs); torch.cuda.synchronize(); copy_alone.append(e0.elapsed_time(e1))
                    row = dict(n=n, m=m, front_alone_ms=st.median(alone), front_with_copy_ms=st.median(x[0] for x in both),
                               copy_alone_ms=st.median(copy_alone), copy_with_front_ms=st.median(x[1] for x in both))
                    row["front_slowdown_pct"] = 100 * (row["front_with_copy_ms"] / row["front_alone_ms"] - 1)
                    row["copy_slowdown_pct"] = 100 * (row["copy_with_front_ms"] / row["copy_alone_ms"] - 1)
                    rows.append(row); print({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
                    del fr
                del r; torch.cuda.empty_cache()
        else:
            pts = [tuple(map(int, s.split(':'))) for s in a.points] if a.points else POINTS
            for n, new in pts:
                r = Req(m_, n, new, g)
                ms = sorted({0} | {m for m in a.ms if m < n}) if a.ms else sorted({0 if f == 0 else n if f == 1.0 else max(16, round(f * n / 16) * 16) for f in FRACS})
                ref = None
                for m in ms:
                    fr = Front(r, m) if m > 0 else None
                    for b in r.bufs: b.zero_()
                    run_hybrid(r, fr, m)
                    lg = r.logits.clone()
                    if m == 0: ref = lg
                    checks.append(dict(n=n, new=new, m=m, maxdiff_vs_load_all=(lg.float() - ref.float()).abs().max().item(),
                                       argmax_equal=bool(lg.float().argmax() == ref.float().argmax())))
                    for _ in range(3): run_hybrid(r, fr, m)
                    ts = [run_hybrid(r, fr, m) for _ in range(a.trials)]
                    rows += [dict(n=n, new=new, m=m, trial=t, ms=x) for t, x in enumerate(ts)]
                    print(f"n={n:5d} new={new:4d} m={m:5d} p50 {st.median(ts):7.2f} ms [{min(ts):.2f}, {max(ts):.2f}]  maxdiff {checks[-1]['maxdiff_vs_load_all']:.4f}", flush=True)
                    del fr
                del r; torch.cuda.empty_cache()
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(dict(checks=checks, trials=a.trials, torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                   start=time.strftime("%Y-%m-%dT%H:%M:%S")), open(path.replace(".csv", ".json"), "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
