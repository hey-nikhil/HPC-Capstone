#!/usr/bin/env python3
"""cache_sim.py: predicted prefix-cache hit rate and unloaded TTFT for a KV-Bench trace (CPU only, before any vLLM run).

    python analysis/cache_sim.py            # all iso/press/share/lec traces x policies x pool sizes

A first-order model of vLLM's prefix cache, replayed over the real trace one request at a time (no concurrency):
  - KV is cached in full blocks of `--block` tokens, identified by a hash chain (block i depends on blocks 0..i-1).
    policy tenant puts the tenant's salt at the start of the chain (vLLM cache_salt), so tenants never share.
  - Free blocks are evicted LRU; a finished request's blocks are touched tail first, so its tail is evicted first.
  - A request can reuse at most (n-1)//block blocks (vLLM always computes the last prompt token).
  - Output tokens (max_tokens, unique) are cached too, so they also take pool space.
  - tier: a CPU LRU of --cpu-gib that stores every computed block; GPU misses found there are reloaded.
TTFT (unloaded, prefill only, no queueing or decode interference) =
  recompute(uncached tokens) from the measured recompute curve (reload_probe.py) + (T0 + reloaded*s/B if anything is reloaded).
So predicted TTFT is a lower bound; under load add queueing. Output: results/<tag>/predictions/cache_sim.csv.
"""
import argparse, csv, json, os, statistics as st, sys
from collections import OrderedDict
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../config"))   # config/
from config import CFG, MODEL, path as cfg_path
from predict import kv_bytes_per_token

TRACES = ["iso-t01", "iso-t04", "iso-t16", "iso-t64", "press-k002", "press-k004", "press-k008", "press-k016",
          "press-k032", "press-k064", "press-zipf-k064", "press-cyc-k008", "press-cyc-k016", "press-cyc-k064",
          "share-f00", "share-f50", "share-f95", "lec"]
WARMUP = {"iso": CFG["experiments"]["isolation_discard"]}                   # first 100 iso requests discarded (MHA doc section 2); others keep all


def recompute_curve(path):
    """Median recompute ms per n from reload_probe.py, plus (1 token, decode-step ms) as the small-n end point."""
    d = {}
    for r in csv.DictReader(open(path)):
        if r["variant"] == "recompute": d.setdefault(int(r["n"]), []).append(float(r["ms"]))
    pts = sorted((n, st.median(v)) for n, v in d.items())
    return [(1, CFG["predict"]["decode_step_ms"])] + pts   # graph decode step, batch 1 (decode_graph.csv)


def interp(pts, n):
    if n <= 0: return 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if n <= x1: return y0 + (y1 - y0) * (n - x0) / (x1 - x0)
    (x0, y0), (x1, y1) = pts[-2:]
    return y1 + (y1 - y0) * (n - x1) / (x1 - x0)          # linear beyond 4096


class LRU:
    def __init__(self, cap): self.cap, self.d = cap, OrderedDict()
    def run(self, chain):                                  # leading blocks present
        h = 0
        while h < len(chain) and chain[h] in self.d: h += 1
        return h
    def touch(self, chain):
        for b in reversed(chain):                           # tail first, so the head ends most recent
            self.d[b] = None; self.d.move_to_end(b)
        while len(self.d) > self.cap: self.d.popitem(last=False)


def simulate(reqs, ids, policy, pool_tokens, bs, tier_tokens, t0, a):
    gpu, cpu = LRU(pool_tokens // bs), LRU(tier_tokens // bs) if tier_tokens else None
    out = []
    for i, (r, t) in enumerate(zip(reqs, ids)):
        salt = f"tenant-{r['tenant']}" if policy == "tenant" else ""
        h, chain = hash(salt), []
        full = t + [-(i + 1)] * r["max_tokens"]             # output tokens: unique per request
        for j in range(len(full) // bs):
            h = hash((h, tuple(full[j * bs:(j + 1) * bs]))); chain.append(h)
        usable = (len(t) - 1) // bs
        g = gpu.run(chain[:usable]) if policy != "off" else 0
        c = cpu.run(chain[g:usable]) if cpu and policy != "off" else 0
        uncached, reloaded = len(t) - (g + c) * bs, c * bs
        ttft = interp(a.curve, uncached) + ((t0 + reloaded * a.s / a.B / 1e6) if reloaded else 0)
        if policy != "off":
            gpu.touch(chain)
            # vLLM's tier stores prompt blocks only (offload_prompt_only defaults to True, vllm/v1/kv_offload/base.py:790).
            # Fixed 2026-11-24, after the isolation runs with a CPU tier; the frozen isolation predictions were made with cpu.touch(chain).
            if cpu: cpu.touch(chain[:len(t) // bs])
        out.append(dict(prompt=len(t), gpu_hit=g * bs, cpu_hit=c * bs, ttft=ttft))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default=CFG["tag"])
    ap.add_argument("--config", default=CFG["model"]["config"])
    ap.add_argument("--tokenizer", default=MODEL)
    ap.add_argument("--data", default=cfg_path(CFG["paths"]["data"]) + "/v1")
    ap.add_argument("--pools", default=",".join(map(str, CFG["predict"]["pool_tokens"])), help="GPU pool tokens (predict.py, overhead 1.0/0.75/0.5 GiB)")
    ap.add_argument("--blocks", default=",".join(map(str, CFG["predict"]["blocks"])), help="64 = vLLM 0.34 resolved default (env/vllm_metrics.txt)")
    ap.add_argument("--cpu-gib", type=float, default=CFG["offload"]["tier_gib"], help="CPU tier size (MHA doc starts at 4 GiB)")
    ap.add_argument("--B", type=float, default=CFG["predict"]["B_gb_s"], help="GB/s, reload_probe pinned fit")
    ap.add_argument("--name", default="cache_sim", help="output CSV name (e.g. cache_sim_cpu8 for a tier sweep)")
    ap.add_argument("--T0", default=",".join(map(str, CFG["predict"]["T0_ms"])), help="ms, engine fixed cost per reload (range; copy path alone is 0.07)")
    a = ap.parse_args()
    t0s = [float(x) for x in a.T0.split(",")]
    a.s = kv_bytes_per_token(json.load(open(a.config)))
    a.curve = recompute_curve(f"results/{a.tag}/{CFG['folders']['reload_probe']}/reload.csv")
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    rows = []
    for tr in TRACES:
        reqs = [json.loads(l) for l in open(f"{a.data}/{tr}.jsonl")]
        ids = [tok(r["prompt"], add_special_tokens=False)["input_ids"] for r in reqs]
        skip = WARMUP.get(tr.split("-")[0], 0)
        for bs in map(int, a.blocks.split(",")):
            for pool in map(int, a.pools.split(",")):
                cases = [("off", 0, None), ("global", 0, None), ("tenant", 0, None)]
                cases += [(p, int(a.cpu_gib * 2 ** 30 / a.s), t0) for p in ("global", "tenant") for t0 in t0s]
                for policy, tier, t0 in cases:
                    if policy == "tenant" and not tr.startswith("iso"): continue      # one tenant: same as global
                    res = simulate(reqs, ids, policy, pool, bs, tier, t0, a)[skip:]
                    p = sum(x["prompt"] for x in res); tt = sorted(x["ttft"] for x in res)
                    rows.append(dict(trace=tr, policy=policy, tier=bool(tier), T0_ms=t0 if tier else "", block=bs, pool_tokens=pool,
                                     requests=len(res), gpu_hit_rate=sum(x["gpu_hit"] for x in res) / p,
                                     cpu_hit_rate=sum(x["cpu_hit"] for x in res) / p, ttft_p50_ms=st.median(tt),
                                     ttft_p99_ms=tt[min(len(tt) - 1, int(0.99 * len(tt)))], ttft_mean_ms=st.mean(tt)))
        print(tr, "done", flush=True)
    out = f"results/{a.tag}/predictions"; os.makedirs(out, exist_ok=True)
    with open(f"{out}/{a.name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", f"{out}/{a.name}.csv", len(rows), "rows")
