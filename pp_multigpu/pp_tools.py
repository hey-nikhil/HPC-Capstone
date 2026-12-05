#!/usr/bin/env python3
"""pp_tools.py: small tools for the pipeline-parallel (PP) reload run on several GPUs. Each subcommand runs alone.

Against a running server (pp_multigpu/pp_server.sh, model from $MODEL):
  kvbench --out D     KV-Bench v1 reload trace, a small subset (2 groups per prefix length = 108 requests), replayed in order
  calib   --out D     T0 + C: TTFT of a GPU prefix hit (n cached, `new` tokens computed) and of a cold request
  exact   --out F     outputs after a reload: 64 greedy tokens + first-token top-5 logprobs, for the exactness check
GPU only, no server:
  engines --out F     copy engines per GPU (cudaDevAttrAsyncEngineCount): 1 engine = H2D and D2H share it (HoL)
  multi   --gpus 0,1 --dir H2D --out F    concurrent pinned copies, one process per GPU, started together
CPU only:
  compare REF F...    exactness: token ids equal? first-token logprob difference vs the reference file
  trace --sqlite F --out F      nsys SQLite -> per reload and GPU: copy window, GB/s, overlap of GPUs, stagger
  predict --model M --multi F --calib F... --out F   frozen predictions from calibration (+ .sha256)
  summary --root results/pp     all matrix CSVs -> summary.csv (median, min-max, per-session medians)
"""
import argparse, csv, ctypes, glob, http.client, json, os, statistics as st, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
KVB = os.path.normpath(f"{HERE}/../dataset/generators")          # KV-Bench v1 (fingerprint 67c52c0bcb90ef09)
M = os.environ.get("MODEL", "Qwen/Qwen1.5-0.5B-Chat")


def req(body, path="/v1/completions"):
    """One streamed request. Returns (ttft_ms, usage dict, generated text pieces)."""
    c = http.client.HTTPConnection("localhost", 8000, timeout=600)
    body = dict(model=M, temperature=0, stream=True, stream_options={"include_usage": True}, **body)
    t0 = time.monotonic(); c.request("POST", path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = c.getresponse(); assert r.status == 200, r.read()[:300]
    first, usage, chunks = None, {}, []
    while line := r.readline():
        if not line.startswith(b"data: {"): continue
        if first is None: first = time.monotonic()
        d = json.loads(line[6:])
        if d.get("usage"): usage = d["usage"]
        chunks += d.get("choices") or []
    c.close()
    return (first - t0) * 1e3, usage, chunks


def post(path):
    c = http.client.HTTPConnection("localhost", 8000, timeout=60); c.request("POST", path, b""); r = c.getresponse(); r.read(); assert r.status == 200, path


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", path, len(rows), "rows")


def kvbench(a):
    """Export the reload trace for this pool size (flush = 1.2x pool), keep the first `groups_per_n` groups of every prefix
    length, replay them one at a time. probe = the prefix after the flush evicted it from the GPU (reload from CPU, or
    recompute in off mode); ok = cached tokens as expected and the server's prompt length equals KV-Bench's count."""
    exp = f"{a.out}/kvbench_export.jsonl"
    os.makedirs(a.out, exist_ok=True)
    subprocess.run([sys.executable, f"{KVB}/load.py", "export", "--trace", "reload", "--pool-tokens", str(a.pool_tokens), "--out", exp], check=True)
    recs = [json.loads(l) for l in open(exp)]
    keep, seen = set(), {}
    for r in recs:
        if r["group"] not in keep and seen.get(r["n_prefix"], 0) < a.groups_per_n and r["phase"] == "warm":
            keep.add(r["group"]); seen[r["n_prefix"]] = seen.get(r["n_prefix"], 0) + 1
    post("/reset_prefix_cache"); rows = []
    for r in (r for r in recs if r["group"] in keep):
        ttft, u, _ = req(dict(prompt=r["prompt"], max_tokens=r["max_tokens"], min_tokens=r["min_tokens"], ignore_eos=True))
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        want = {"probe": 0 if a.mode.startswith("off") else r["n_prefix"], "hit": r["n_prefix"]}.get(r["phase"])
        ok = (want is None or cached == want) and (r["prompt_tokens"] is None or r["prompt_tokens"] == u.get("prompt_tokens"))
        if r["phase"] != "flush":
            rows.append(dict(mode=a.mode, group=r["group"], phase=r["phase"], n=r["n_prefix"], prompt_tokens=u.get("prompt_tokens"),
                             kvbench_tokens=r["prompt_tokens"], cached=cached, ttft_ms=round(ttft, 2), ok=int(ok)))
    write_csv(f"{a.out}/kvbench.csv", rows)
    bad = [r for r in rows if not r["ok"]]
    print(f"ok {len(rows) - len(bad)}/{len(rows)}" + (f"; first bad: {bad[0]}" if bad else ""))


def ids(tag, k):                                            # same random token ids as lmcache_probe.ids
    import random; r = random.Random(tag); return [r.randrange(1000, 150000) for _ in range(k)]


def calib(a):
    """hit: prefix n cached on the GPU, `new` suffix tokens computed -> TTFT = T0 + C(new) (+ (N-1)h under PP).
    cold: nothing cached -> TTFT = prefill of n+new tokens (what 'off' mode pays on a reload)."""
    rows = []
    for n, new in [tuple(map(int, p.split(":"))) for p in a.points.split(",")]:
        for rep in range(-1, a.reps):                       # rep -1 = warm-up, dropped
            pre = ids(f"cal{n}-{new}-{rep}", n)
            t_cold, u, _ = req(dict(prompt=pre + ids(f"cala{rep}", new), max_tokens=1))
            t_hit, u2, _ = req(dict(prompt=pre + ids(f"calb{rep}", new), max_tokens=1))
            if rep >= 0:
                rows.append(dict(mode=a.mode, pp=a.pp, n=n, new=new, rep=rep, cold_ms=round(t_cold, 2), hit_ms=round(t_hit, 2),
                                 hit_cached=(u2.get("prompt_tokens_details") or {}).get("cached_tokens")))
    write_csv(f"{a.out}/calib.csv", rows)


def exact(a):
    """Store a prefix (cold request), drop the GPU prefix cache, then reload it with a new suffix and generate `tokens`
    greedy tokens with top-5 logprobs. In off mode the second request recomputes instead: the reference for 'same output'."""
    out = {}
    for i in range(a.prompts):
        pre = ids(f"ex{i}", a.n)
        req(dict(prompt=pre + ids(f"exa{i}", a.new), max_tokens=1)); time.sleep(0.5)
        post("/reset_prefix_cache")
        _, u, ch = req(dict(prompt=pre + ids(f"exb{i}", a.new), max_tokens=a.tokens, ignore_eos=True, logprobs=5))
        lp = [c.get("logprobs") or {} for c in ch]
        out[str(i)] = dict(cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                           tokens=[t for l in lp for t in (l.get("tokens") or [])],
                           top5_first=(lp[0].get("top_logprobs") or [{}])[0] if lp else {})
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(out, open(a.out, "w")); print("wrote", a.out)


def compare(a):
    """Per prompt: tokens identical to the reference? max |logprob difference| over the reference's top-5 first tokens."""
    ref = json.load(open(a.ref)); rows = []
    name = lambda f: "/".join(f.split("/")[-3:-1])                 # e.g. s2/q7_lw_pp4 or smoke/q7_lwctl_pp4
    for f in a.files:
        d = json.load(open(f))
        for k, r in ref.items():
            x = d[k]; common = set(r["top5_first"]) & set(x["top5_first"])
            diff = max((abs(r["top5_first"][t] - x["top5_first"][t]) for t in common), default=float("inf"))
            first_div = next((j for j, (p, q) in enumerate(zip(r["tokens"], x["tokens"])) if p != q), None)
            rows.append(dict(file=name(f), ref=name(a.ref), prompt=k, cached=x["cached"], tokens_equal=int(r["tokens"] == x["tokens"]),
                             first_divergence=first_div if first_div is not None else "", top5_overlap=len(common), max_lp_diff=round(diff, 4)))
    for r in rows: print(r)
    if a.out: write_csv(a.out, rows)


def engines(a):
    """Copy engines per GPU from the driver API (CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT = 40). 1 engine means a running
    GPU->CPU store and a CPU->GPU load queue behind each other (head-of-line delay); 2 or more means they can overlap."""
    cu = ctypes.CDLL("libcuda.so.1"); assert cu.cuInit(0) == 0
    n = ctypes.c_int(); cu.cuDeviceGetCount(ctypes.byref(n)); rows = []
    for i in range(n.value):
        d, v, name = ctypes.c_int(), ctypes.c_int(), ctypes.create_string_buffer(100)
        cu.cuDeviceGet(ctypes.byref(d), i); cu.cuDeviceGetAttribute(ctypes.byref(v), 40, d); cu.cuDeviceGetName(name, 100, d)
        rows.append(dict(gpu=i, name=name.value.decode(), async_engine_count=v.value))
    for r in rows: print(r)
    write_csv(a.out, rows)


def _copy_worker(gpu, direction, nbytes, iters, barrier, q):
    """One process per GPU. Copies iters x nbytes of pinned memory, starting together with the other GPUs (barrier).
    CUDA events time the GPU side; CLOCK_MONOTONIC (one clock for all processes) gives start/end to prove overlap."""
    import torch
    torch.cuda.set_device(gpu)
    h = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True).fill_(1)       # fill_ touches the pages
    d = torch.empty(nbytes, dtype=torch.uint8, device="cuda"); s_up, s_dn = torch.cuda.Stream(), torch.cuda.Stream()
    h2 = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True).fill_(1); d2 = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    def run(k):
        for _ in range(k):
            if direction in ("H2D", "both"):
                with torch.cuda.stream(s_up): d.copy_(h, non_blocking=True)
            if direction in ("D2H", "both"):
                with torch.cuda.stream(s_dn): h2.copy_(d2, non_blocking=True)
        torch.cuda.synchronize()
    run(3)                                                                      # warm-up
    barrier.wait(); t0 = time.monotonic_ns(); run(iters); t1 = time.monotonic_ns()
    q.put(dict(gpu=gpu, t0=t0, t1=t1, bytes=nbytes * iters * (2 if direction == "both" else 1)))


def multi(a):
    """All listed GPUs copy at the same moment. Per GPU GB/s, plus aggregate = all bytes / (last end - first start).
    Efficiency vs single-GPU numbers is computed later from these rows (same --label naming)."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn"); gpus = [int(g) for g in a.gpus.split(",")]; rows = []
    for t in range(a.trials):
        bar, q = ctx.Barrier(len(gpus)), ctx.Queue()
        ps = [ctx.Process(target=_copy_worker, args=(g, a.dir, a.mib << 20, a.iters, bar, q)) for g in gpus]
        [p.start() for p in ps]; res = [q.get(timeout=300) for _ in ps]; [p.join() for p in ps]
        t0, t1 = min(r["t0"] for r in res), max(r["t1"] for r in res)
        overlap = (min(r["t1"] for r in res) - max(r["t0"] for r in res)) / (t1 - t0)   # 1 = all copied together the whole time
        for r in res:
            rows.append(dict(label=a.label, gpus=a.gpus, dir=a.dir, trial=t, gpu=r["gpu"], gb_s=round(r["bytes"] / (r["t1"] - r["t0"]), 2),
                             agg_gb_s=round(sum(x["bytes"] for x in res) / (t1 - t0), 2), overlap=round(overlap, 3)))
        print(f"{a.label} {a.dir} trial {t}: per GPU {[x['gb_s'] for x in rows[-len(res):]]} GB/s, aggregate {rows[-1]['agg_gb_s']}, overlap {rows[-1]['overlap']}", flush=True)
    new = not os.path.exists(a.out); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a", newline="") as f:                                    # one file collects all GPU sets
        w = csv.DictWriter(f, fieldnames=list(rows[0])); new and w.writeheader(); w.writerows(rows)


def trace(a):
    """nsys SQLite export -> one row per (reload, GPU). A reload = a burst of CPU->GPU copies > 1 MB on any GPU,
    separated from the next burst by > `gap_ms` of no such copy. Per GPU: copy window, bytes, GB/s, kernel time inside
    the window. Per reload: wall (first start to last end over all GPUs), overlap (time all GPUs copy at once / wall),
    start offset of each GPU from the first one (the PP stagger)."""
    import sqlite3
    c = sqlite3.connect(a.sqlite)
    tables = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
    if not {"CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_KERNEL"} <= tables:
        return print("no GPU memcpy/kernel tables in", a.sqlite, "(WSL records none; on Linux check --trace=cuda)")
    cp = c.execute("select start, end, deviceId, bytes from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind = 1 and bytes > 1000000 order by start").fetchall()
    kn = c.execute("select start, end, deviceId from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
    bursts, cur = [], []
    for x in cp:
        if cur and x[0] - max(y[1] for y in cur) > a.gap_ms * 1e6: bursts.append(cur); cur = []
        cur.append(x)
    if cur: bursts.append(cur)
    rows = []
    for i, b in enumerate(bursts):
        devs = sorted({x[2] for x in b}); w0, w1 = min(x[0] for x in b), max(x[1] for x in b)
        win = {d: (min(x[0] for x in b if x[2] == d), max(x[1] for x in b if x[2] == d)) for d in devs}
        both = max(0, min(e for _, e in win.values()) - max(s for s, _ in win.values()))
        for d in devs:
            s, e = win[d]; nb = sum(x[3] for x in b if x[2] == d)
            kbusy = sum(max(0, min(k[1], e) - max(k[0], s)) for k in kn if k[2] == d)
            rows.append(dict(trace=os.path.basename(a.sqlite), reload=i, gpu=d, bytes=nb, copy_ms=round((e - s) / 1e6, 3), gb_s=round(nb / (e - s), 2),
                             start_offset_ms=round((s - w0) / 1e6, 3), kernel_in_window_ms=round(kbusy / 1e6, 3),
                             wall_ms=round((w1 - w0) / 1e6, 3), all_gpus_overlap=round(both / (w1 - w0), 3), agg_gb_s=round(sum(x[3] for x in b) / (w1 - w0), 2)))
    for r in rows: print(r)
    write_csv(a.out, rows) if rows else print("no CPU->GPU copies > 1 MB in", a.sqlite)


def kv_bytes(model):
    """KV bytes per token (bf16) from the model's config.json in the local HF cache (same formula as predict.py)."""
    from huggingface_hub import hf_hub_download
    sys.path.insert(0, f"{HERE}/../analysis"); from predict import kv_bytes_per_token
    return kv_bytes_per_token(json.load(open(hf_hub_download(model, "config.json"))))


def predict(a):
    """Frozen predictions (plan section 3) from calibration only. Inputs, all measured on this box before the matrix:
    B[N] = per-GPU CPU->GPU GB/s when N GPUs copy at once (multi_gpu_copy/multi.csv, median), T0 + C from calib.csv (GPU-hit TTFT,
    median: hit(new) = T0 + C(new) + (N-1)h), h = (hit at N - hit at 1) / (N - 1), layers from the config.
    native = T0 + L/N + C + (N-1)h; sync = T0 + max(L + C/N, L/N + C) + (N-1)h; lw = T0 + L/N + C(N-1)/N + C/layers + (N-1)h
    with L = n*s/B[N] the one-GPU copy time at that bandwidth (each of the N stages copies L/N). T0, C, h are lumped from
    hit = T0 + C + (N-1)h, so the formulas use hit(N) directly. off is not predicted here (it is the measured recompute)."""
    from huggingface_hub import hf_hub_download
    mc = json.load(open(hf_hub_download(a.model, "config.json"))); layers = mc["num_hidden_layers"]; s = kv_bytes(a.model)
    mu = list(csv.DictReader(open(a.multi))); B = {}
    for N in (1, 2, 4):
        v = [float(r["gb_s"]) for r in mu if r["dir"] == "H2D" and len(r["gpus"].split(",")) == N]
        if v: B[N] = st.median(v)
    hit = {}                                                       # (N, new) -> median GPU-hit TTFT
    for f in a.calib:
        for r in csv.DictReader(open(f)):
            hit.setdefault((int(r["pp"]), int(r["new"])), []).append(float(r["hit_ms"]))
    hit = {k: st.median(v) for k, v in hit.items()}
    rows = []
    for (N, new), H in sorted(hit.items()):
        if N not in B: continue
        C = H - hit.get((N, 64), H)                                 # compute of the suffix beyond 64 tokens; the 64-token part stays in T0
        for n in a.ns:
            L = n * s / (B[N] * 1e9) * 1e3                          # ms, one GPU copying all n tokens at B[N]
            rows.append(dict(model=a.model, N=N, n=n, new=new, B_gb_s=round(B[N], 2), L_ms=round(L, 2), hit_ms=round(H, 2), C_ms=round(C, 2),
                             native=round(H + L / N, 1), sync=round(H - C + max(L + C / N, L / N + C), 1),
                             lw=round(H - C + L / N + C * (N - 1) / N + C / layers, 1)))
    write_csv(a.out, rows)
    import hashlib; h = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    open(a.out + ".sha256", "w").write(f"{h}  {os.path.basename(a.out)}  frozen {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n"); print("sha256", h)


def summary(a):
    """All matrix CSVs -> one row per (cell, n, new, D): reload TTFT median and min-max over every ok row, median of each
    session, ok count. Cells come from the folder names results/pp/matrix/s<k>/<cell>/."""
    groups = {}
    for f in glob.glob(f"{a.root}/matrix/s*/*/dl_*/*_s*.csv"):          # decode_load output: matrix/s<k>/<cell>/dl_a|dl_b/
        if os.path.basename(f).startswith(("itl_", "quick_")): continue
        cell = f.split("/")[-3]
        for r in csv.DictReader(open(f)):
            g = groups.setdefault((cell, int(r["n"]), int(r["new"]), int(r["D"])), {"ok": [], "bad": 0, "sess": {}})
            if r["ok"] == "1": g["ok"].append(float(r["ttft_ms"])); g["sess"].setdefault(r["session"], []).append(float(r["ttft_ms"]))
            else: g["bad"] += 1
    rows = [dict(cell=c, n=n, new=new, D=D, ttft_median=round(st.median(g["ok"]), 2) if g["ok"] else "", ttft_min=min(g["ok"], default=""),
                 ttft_max=max(g["ok"], default=""), session_medians=" ".join(f"{st.median(v):.1f}" for _, v in sorted(g["sess"].items())),
                 ok=len(g["ok"]), not_ok=g["bad"]) for (c, n, new, D), g in sorted(groups.items())]
    write_csv(f"{a.root}/summary.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("kvbench"); p.add_argument("--out", required=True); p.add_argument("--mode", required=True)
    p.add_argument("--pool-tokens", type=int, default=10240); p.add_argument("--groups-per-n", type=int, default=2); p.set_defaults(f=kvbench)
    p = sub.add_parser("calib"); p.add_argument("--out", required=True); p.add_argument("--mode", required=True); p.add_argument("--pp", type=int, required=True)
    p.add_argument("--points", default="4096:64,4096:600"); p.add_argument("--reps", type=int, default=5); p.set_defaults(f=calib)
    p = sub.add_parser("exact"); p.add_argument("--out", required=True); p.add_argument("--prompts", type=int, default=3)
    p.add_argument("--n", type=int, default=3072); p.add_argument("--new", type=int, default=170); p.add_argument("--tokens", type=int, default=64); p.set_defaults(f=exact)
    p = sub.add_parser("compare"); p.add_argument("ref"); p.add_argument("files", nargs="+"); p.add_argument("--out", default=""); p.set_defaults(f=compare)
    p = sub.add_parser("engines"); p.add_argument("--out", required=True); p.set_defaults(f=engines)
    p = sub.add_parser("multi"); p.add_argument("--gpus", required=True); p.add_argument("--dir", choices=["H2D", "D2H", "both"], default="H2D")
    p.add_argument("--label", default=""); p.add_argument("--mib", type=int, default=256); p.add_argument("--iters", type=int, default=20)
    p.add_argument("--trials", type=int, default=3); p.add_argument("--out", required=True); p.set_defaults(f=multi)
    p = sub.add_parser("trace"); p.add_argument("--sqlite", required=True); p.add_argument("--out", required=True)
    p.add_argument("--gap-ms", type=float, default=50); p.set_defaults(f=trace)
    p = sub.add_parser("predict"); p.add_argument("--model", required=True); p.add_argument("--multi", required=True); p.add_argument("--calib", nargs="+", required=True)
    p.add_argument("--ns", type=int, nargs="+", default=[1024, 4096, 8192]); p.add_argument("--out", required=True); p.set_defaults(f=predict)
    p = sub.add_parser("summary"); p.add_argument("--root", default="results/pp"); p.set_defaults(f=summary)
    a = ap.parse_args(); a.f(a)
