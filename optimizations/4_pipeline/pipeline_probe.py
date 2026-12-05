#!/usr/bin/env python3
"""pipeline_probe.py: Does a per-layer reload/compute pipeline hide the copy behind the suffix compute?

Setup (one request with a cached prefix of n tokens and `new` uncached tokens, Qwen1.5-0.5B, fp16, no server):
  serial    : copy the prefix KV of all 24 layers (pinned host -> GPU), then run the suffix through all layers.
  pipelined : same copies on a second stream; layer i's compute waits only for layer i's copy (cudaStreamWaitEvent).
  copy_only / compute_only : the two parts alone (L and C in the prediction P = max(L,C) + min(L,C)/24).
Both modes replay the same 24 per-layer CUDA graphs, so the kernels and the numbers are identical; only the waits differ.
The layer code is a small re-implementation of Qwen2 (below) so that each layer can be a graph and wait for its own KV;
logits are checked against Hugging Face (fp16 tolerance) and serial vs pipelined (must be bit-identical).

    python optimizations/4_pipeline/pipeline_probe.py            # sweep, writes results/<tag>/pipeline/pipeline.csv
    python optimizations/4_pipeline/pipeline_probe.py --quick    # one point, for a smoke test
"""
import argparse, csv, json, os, statistics as st, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../config"))   # config/
from config import CFG, MODEL

NS = [512, 1024, 2048, 3072]
NEWS = [64, 170, 512]
GROUPS = [1, 4]            # layers per copy/event in the pipelined variant (1 = per layer)


class Req:
    """All buffers and the 24 captured layer graphs for one (n, new) shape."""

    def __init__(self, m, n, new, g):
        cfg = m.config; self.m, self.n, self.new = m, n, new
        self.L, self.H, self.D = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.hidden_size // cfg.num_attention_heads
        dev = "cuda"
        ids = torch.randint(0, min(150000, cfg.vocab_size), (1, n + new), generator=g).to(dev)
        self.ids = ids
        with torch.no_grad():
            ref = m(ids, use_cache=True, logits_to_keep=1)                   # HF reference: last-token logits and the real KV
        self.ref_logits = ref.logits[0, -1].float()
        # prefix KV, token-major [L, 2, n, H, D], pinned on the host (what a CPU tier holds)
        kv = torch.stack([torch.stack([l.keys[0, :, :n], l.values[0, :, :n]]) for l in ref.past_key_values.layers])  # [L,2,H,n,D]
        self.host = torch.empty((self.L, 2, n, self.H, self.D), dtype=torch.float16, pin_memory=True)
        self.host.copy_(kv.permute(0, 1, 3, 2, 4)); del kv, ref
        self.bufs = [torch.zeros((2, n + new, self.H, self.D), dtype=torch.float16, device=dev) for _ in range(self.L)]
        pos = torch.arange(n, n + new, device=dev)[None]
        emb = m.model.embed_tokens(ids[:, n:])                               # [1,new,hidden]
        cos, sin = m.model.rotary_emb(emb, pos)
        self.cos, self.sin = cos, sin
        # suffix token j sees the whole prefix and suffix tokens <= j
        self.mask = (torch.arange(n + new, device=dev)[None, :] <= (n + torch.arange(new, device=dev))[:, None])
        self.hs = [emb[0].clone()] + [torch.empty_like(emb[0]) for _ in range(self.L)]   # layer i: hs[i] -> hs[i+1]
        self.logits = torch.empty(cfg.vocab_size, dtype=torch.float16, device=dev)
        self.graphs = []
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):                                               # warm-up before capture
                for i in range(self.L): self.layer(i)
                self.head()
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        for i in range(self.L + 1):                                          # last graph = final norm + lm_head
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                self.layer(i) if i < self.L else self.head()
            self.graphs.append(gr)
        torch.cuda.synchronize()

    def load_layer(self, i):           # host -> GPU, two contiguous copies (K, V)
        for kv in (0, 1): self.bufs[i][kv, :self.n].copy_(self.host[i, kv], non_blocking=True)

    def layer(self, i):
        m, n, new, H, D = self.m, self.n, self.new, self.H, self.D
        lyr = m.model.layers[i]; a = lyr.self_attn; buf = self.bufs[i]
        h = self.hs[i]
        x = lyr.input_layernorm(h)
        q = a.q_proj(x).view(1, new, H, D).transpose(1, 2)
        k = a.k_proj(x).view(1, new, H, D).transpose(1, 2)
        v = a.v_proj(x).view(1, new, H, D).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, self.cos, self.sin)
        buf[0, n:].copy_(k[0].transpose(0, 1)); buf[1, n:].copy_(v[0].transpose(0, 1))
        K = buf[0].permute(1, 0, 2)[None]; V = buf[1].permute(1, 0, 2)[None]  # [1,H,n+new,D] views, no copy
        o = F.scaled_dot_product_attention(q, K, V, attn_mask=self.mask)
        h = h + a.o_proj(o.transpose(1, 2).reshape(new, H * D))
        h = h + lyr.mlp(lyr.post_attention_layernorm(h))
        self.hs[i + 1].copy_(h)

    def head(self):
        self.logits.copy_(self.m.lm_head(self.m.model.norm(self.hs[self.L][-1:]))[0])

    # ---- the four timed variants; each returns GPU milliseconds from the first enqueue to the last kernel
    def run(self, mode, group=1):
        cs = self.copy_stream; main = torch.cuda.current_stream()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(main)
        if mode != "compute_only":
            cs.wait_event(e0)                                                # copies start when the request starts
            ready = []
            with torch.cuda.stream(cs):
                for i in range(self.L):
                    self.load_layer(i)
                    if (i + 1) % group == 0 or i == self.L - 1:
                        ev = torch.cuda.Event(); ev.record(cs); ready.append((i, ev))
            if mode == "serial": main.wait_event(ready[-1][1])               # wait for the last layer's copy once
        if mode != "copy_only":
            j = 0
            for i in range(self.L):
                if mode == "pipelined":
                    while ready[j][0] < i: j += 1                           # first event whose group covers layer i
                    main.wait_event(ready[j][1])
                self.graphs[i].replay()
            self.graphs[self.L].replay()
        else:
            main.wait_event(ready[-1][1])
        e1.record(main); torch.cuda.synchronize()
        return e0.elapsed_time(e1)

    copy_stream = None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=15)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default=CFG["tag"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = f"results/{a.tag}/pipeline"; os.makedirs(out, exist_ok=True)
    path = f"{out}/pipeline{'_quick' if a.quick else ''}.csv"
    if os.path.exists(path) and not a.force: raise SystemExit(f"{path} exists (use --force)")
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).cuda().eval()
    Req.copy_stream = torch.cuda.Stream()
    g = torch.Generator().manual_seed(766)
    rows, checks = [], []
    pts = [(1024, 170)] if a.quick else [(n, w) for n in NS for w in NEWS]
    with torch.inference_mode():
        for n, new in pts:
            r = Req(m, n, new, g)
            modes = [("compute_only", 1), ("copy_only", 1), ("serial", 24)] + [("pipelined", gs) for gs in GROUPS]
            # correctness: bit-identical serial vs pipelined, and close to Hugging Face
            outs = {}
            for mode, gs in modes:
                if mode in ("copy_only",): continue
                for b in r.bufs: b[:, :n].zero_()
                r.run(mode, gs); outs[(mode, gs)] = r.logits.clone()
            ref = r.ref_logits
            chk = dict(n=n, new=new,
                       serial_vs_pipelined_maxdiff=max((outs[("serial", 24)].float() - outs[("pipelined", gs)].float()).abs().max().item() for gs in GROUPS),
                       vs_hf_maxdiff=(outs[("serial", 24)].float() - ref).abs().max().item(),
                       vs_hf_argmax_equal=bool(outs[("serial", 24)].float().argmax() == ref.argmax()))
            checks.append(chk); print(chk, flush=True)
            for mode, gs in modes:
                for _ in range(3): r.run(mode, gs)
                ts = [r.run(mode, gs) for _ in range(a.trials)]
                for t, ms in enumerate(ts):
                    rows.append(dict(n=n, new=new, mode=mode, group=gs if mode == "pipelined" else 0, trial=t, ms=ms))
                print(f"n={n:5d} new={new:4d} {mode:13s} g={gs:2d} p50 {st.median(ts):7.2f} ms  [{min(ts):.2f}, {max(ts):.2f}]", flush=True)
            del r; torch.cuda.empty_cache()
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(dict(checks=checks, trials=a.trials, torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                   start=time.strftime("%Y-%m-%dT%H:%M:%S")), open(path.replace(".csv", ".json"), "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
