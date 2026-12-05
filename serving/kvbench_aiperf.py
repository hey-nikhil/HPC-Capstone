#!/usr/bin/env python3
"""kvbench_aiperf.py: run one KV-Bench point against the local vLLM server with aiperf, and summarise it.

    python serving/kvbench_aiperf.py point --exp load_curve --name latp_r2.0 --trace lat-p --rate 2 --policy off --slice 0:100
    python serving/kvbench_aiperf.py summary --exp load_curve          # one CSV row per point -> results/<tag>/<exp>/summary.csv
    python serving/kvbench_aiperf.py reload --exp reload --name reload_off4   # per-phase TTFT + T0/B fit for the reload trace
    python serving/kvbench_aiperf.py aggregate --exp load_curve --reps serving   # across results/<tag>/serving/rep*/load_curve -> serving/load_curve_agg.csv

point = export (data/kvbench/load.py, --pool-tokens from results/<tag>/pool.txt) -> slice -> convert to aiperf
single_turn JSONL (text, timestamp ms re-based to 0, output_length, extra = min_tokens/ignore_eos/temperature/cache_salt)
-> reset the prefix cache (POST /reset_prefix_cache) -> canary
-> aiperf (completions endpoint: no chat template, so KV-Bench token counts hold; streaming for TTFT; fixed schedule =
the trace's own arrival times; server token counts; client on cores 8-11, nice) -> canary. GPU telemetry logged throughout.
Outputs: results/<tag>/<exp>/<name>/{aiperf/, point.json}. Skips a point whose point.json exists (--force to redo).
TPOT here = aiperf inter_token_latency = (request latency - TTFT) / (output tokens - 1), per request.
"""
import argparse, csv, json, os, subprocess, sys, time, urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../config"))   # config/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../analysis"))   # analysis/
from config import CFG, MODEL, ROOT, URL, path as cfg_path
from predict import kv_bytes_per_token

DATA = cfg_path(CFG["paths"]["data"])
PY, AIPERF = cfg_path(CFG["paths"]["venv"]) + "/bin/python", cfg_path(CFG["paths"]["aiperf_venv"]) + "/bin/aiperf"


def pool_tokens(tag):
    return int(open(f"{ROOT}/results/{tag}/pool.txt").read().split("tokens")[0].split(":")[1].replace(",", ""))


def export(a, out):
    cmd = [PY, f"{ROOT}/dataset/generators/load.py", "export", "--trace", a.trace, "--policy", a.policy, "--pool-tokens", str(pool_tokens(a.tag)), "--out", out]
    if a.rate: cmd += ["--rate", str(a.rate)]
    subprocess.run(cmd, cwd=DATA, check=True, capture_output=True)
    lo, hi = (int(x) if x else None for x in a.slice.split(":"))
    return [json.loads(l) for l in open(out)][lo:hi]


WARM = 2   # warm-up entries at the start of every aiperf input; aiperf's first request pays client setup (~200 ms)


def convert(reqs, out):
    """The first WARM lines are warm-up copies of the first prompts with a unique prefix (so their hash chain shares no
    block with the trace), sent at 0 and 500 ms; the trace starts at 2 s, re-based to its own first arrival."""
    t0 = reqs[0].get("arrival_s", 0.0)
    seq = sequential(reqs)                  # sequential traces (reload): no timestamps, aiperf sends one at a time in file order
    with open(out, "w") as f:
        for i, r in enumerate(reqs[:WARM]):
            extra = {k: r[k] for k in ("min_tokens", "ignore_eos", "temperature") if k in r}
            d = dict(text=f"warm-up {i} {time.time()} " + r["prompt"], output_length=r["max_tokens"], extra=extra)
            if not seq: d["timestamp"] = 500.0 * i
            f.write(json.dumps(d) + "\n")
        for i, r in enumerate(reqs):
            extra = {k: r[k] for k in ("min_tokens", "ignore_eos", "temperature", "cache_salt") if k in r}
            d = dict(text=r["prompt"], output_length=r["max_tokens"], extra=extra)
            if not seq: d["timestamp"] = 2000.0 + (r["arrival_s"] - t0) * 1e3
            f.write(json.dumps(d) + "\n")


def sequential(reqs):
    return reqs[0].get("mode") == "sequential"


def post(path, body=None):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode() if body else b"", method="POST",
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=120).status


def canary(label, tag):
    out = subprocess.run([PY, "run/canary_gemm.py", "--label", label, "--out", f"results/{tag}/canary.csv"],
                         cwd=ROOT, capture_output=True, text=True).stdout.strip().splitlines()
    return eval(out[-1]) if out else {}                                      # canary prints one dict


def point(a):
    d = f"{ROOT}/results/{a.tag}/{a.exp}/{a.name}"
    if os.path.exists(f"{d}/point.json") and not a.force:
        print("skip (exists)", d); return
    os.makedirs(d, exist_ok=True)
    reqs = export(a, f"{d}/export.jsonl")
    convert(reqs, f"{d}/aiperf_input.jsonl")
    reset = post("/reset_prefix_cache")
    tele = subprocess.Popen(["bash", "run/gpu_log.sh", f"results/{a.tag}/telemetry/{a.exp}_{a.name}.csv", "500"], cwd=ROOT)
    c0 = {} if a.no_canary else canary(f"before_{a.exp}_{a.name}", a.tag)
    t0 = time.strftime("%Y-%m-%dT%H:%M:%S")
    cmd = ["taskset", "-c", CFG["client"]["cores"], "nice", AIPERF, "profile", "--model", MODEL, "--url", URL, "--endpoint-type", "completions",
           "--streaming", "--input-file", f"{d}/aiperf_input.jsonl", "--custom-dataset-type", "single_turn",
           *(["--concurrency", "1", "--dataset-sampling-strategy", "sequential", "--request-count", str(len(reqs) + WARM)]
             if sequential(reqs) else ["--fixed-schedule"]),
           "--tokenizer", MODEL, "--use-server-token-count", "--random-seed", str(CFG["client"]["seed"]), "--artifact-dir", f"{d}/aiperf",
           "--ui-type", "none", "--no-gpu-telemetry"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))
    c1 = {} if a.no_canary else canary(f"after_{a.exp}_{a.name}", a.tag)
    tele.terminate()
    if r.returncode: print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit(f"aiperf failed: {a.name}")
    json.dump(dict(exp=a.exp, name=a.name, trace=a.trace, policy=a.policy, rate=a.rate, slice=a.slice, requests=len(reqs),
                   pool_tokens=pool_tokens(a.tag), dataset_fingerprint=reqs[0].get("dataset_fingerprint"), start=t0,
                   reset_prefix_cache_status=reset, warmup_requests=WARM, discard=a.discard, canary_before=c0, canary_after=c1,
                   aiperf_cmd=" ".join(cmd), server=open(f"{ROOT}/results/{a.tag}/vllm_logs/current.txt").read().strip()
                   if os.path.exists(f"{ROOT}/results/{a.tag}/vllm_logs/current.txt") else ""),
              open(f"{d}/point.json", "w"), indent=1)
    print(json.dumps(row(d)))


def pct(v, q):
    """Percentile with linear interpolation (numpy's default), q in 0..100."""
    if not v: return float("nan")           # e.g. TPOT when every request has max_tokens = 1
    v = sorted(v); k = (len(v) - 1) * q / 100; f = int(k)
    return v[f] + (v[min(f + 1, len(v) - 1)] - v[f]) * (k - f)


def row(d):
    """One summary row. Latency, throughput and hit rate come from aiperf's per-request records with the WARM warm-up
    requests removed; hit rate = sum(cached prompt tokens) / sum(prompt tokens) from each response's usage
    (vLLM --enable-prompt-tokens-details). Server counters (preemptions, KV usage, server-side hits) cover the whole
    aiperf window, warm-ups included."""
    p = json.load(open(f"{d}/point.json"))
    recs = [json.loads(l) for l in open(f"{d}/aiperf/profile_export.jsonl")]
    skip = WARM + p.get("discard", 0)       # warm-ups + the trace's own fill-up requests (isolation runs: first 100)
    recs = [r for r in recs if r["metadata"]["session_num"] >= skip and "time_to_first_token" in r["metrics"]]
    m = lambda k: [r["metrics"][k]["value"] for r in recs if k in r["metrics"]]
    ttft, tpot, e2e = m("time_to_first_token"), m("inter_token_latency"), m("request_latency")
    start = min(r["metadata"]["request_start_ns"] for r in recs); end = max(r["metadata"]["request_end_ns"] for r in recs)
    dur = (end - start) / 1e9
    cached, prompt = sum(m("usage_prompt_cache_read_tokens")), sum(m("usage_prompt_tokens"))
    sm, head = {}, None                     # the CSV has sections (gauges, counters, histograms), each with its own header
    for r in csv.reader(l for l in open(f"{d}/aiperf/server_metrics_export.csv") if l.strip() and not l.startswith("#")):
        if r[0] == "Endpoint": head = r; continue
        sm.setdefault(r[head.index("Metric")], dict(zip(head, r)))
    def ctr(k): return float(sm[k]["total"]) if k in sm and sm[k].get("total") not in (None, "") else float("nan")
    def gmax(k): return float(sm[k]["max"]) if k in sm and sm[k].get("max") not in (None, "") else float("nan")
    def hcount(k): return float(sm[k]["count"]) if k in sm and sm[k].get("count") not in (None, "") else float("nan")
    sq = ctr("vllm:prefix_cache_queries")
    tokens = prompt + sum(m("output_sequence_length"))
    energy_j, mem_peak = telemetry(f"{ROOT}/results/{os.path.relpath(d, f'{ROOT}/results').split(os.sep)[0]}/telemetry/{p['exp']}_{p['name']}.csv", start, end)
    return dict(exp=p["exp"], name=p["name"], trace=p["trace"], policy=p["policy"], rate=p["rate"], slice=p["slice"],
                requests=len(recs), expected=p["requests"],
                ttft_p50=pct(ttft, 50), ttft_p90=pct(ttft, 90), ttft_p99=pct(ttft, 99), ttft_min=min(ttft), ttft_max=max(ttft),
                tpot_p50=pct(tpot, 50), tpot_p99=pct(tpot, 99), e2e_p50=pct(e2e, 50), e2e_p99=pct(e2e, 99),
                req_s=len(recs) / dur, out_tok_s=sum(m("output_sequence_length")) / dur, duration_s=dur,
                prompt_tokens=prompt, cached_tokens=cached, hit_rate=cached / prompt if prompt else float("nan"),
                server_hit_rate_incl_warmup=ctr("vllm:prefix_cache_hits") / sq if sq else float("nan"),
                preemptions=ctr("vllm:num_preemptions"), kv_usage_max=gmax("vllm:kv_cache_usage_perc"),
                evicted_blocks_est=hcount("vllm:kv_block_idle_before_evict_seconds") / 0.01,   # vLLM samples 1% of blocks
                tier_hit_tokens_incl_warmup=ctr("vllm:external_prefix_cache_hits"), reload_bytes_incl_warmup=ctr("vllm:kv_offload_load_bytes"),
                gpu_energy_j=energy_j, j_per_mtok=energy_j / tokens * 1e6 if tokens else float("nan"), gpu_mem_peak_mib=mem_peak,
                canary_before=p["canary_before"].get("tflops", ""), canary_after=p["canary_after"].get("tflops", ""))


def telemetry(path, start_ns, end_ns):
    """GPU-only energy (J) and peak memory.used (MiB) inside the measured window, from gpu_log.sh (one row per 500 ms;
    nvidia-smi timestamps are local time). Energy = sum of power.draw x 0.5 s over the rows in the window."""
    if not os.path.exists(path): return float("nan"), float("nan")
    e, peak = 0.0, float("nan")
    for r in csv.reader(open(path)):
        try: t = time.mktime(time.strptime(r[0].split(".")[0], "%Y/%m/%d %H:%M:%S")) + float("0." + r[0].split(".")[1])
        except (ValueError, IndexError): continue           # header line
        if start_ns / 1e9 <= t <= end_ns / 1e9:
            e += float(r[4]) * 0.5; peak = max(float(r[7]), peak) if peak == peak else float(r[7])
    return e, peak


def summary(a):
    base = f"{ROOT}/results/{a.tag}/{a.exp}"
    rows = [row(f"{base}/{n}") for n in sorted(os.listdir(base)) if os.path.exists(f"{base}/{n}/point.json")]
    with open(f"{base}/summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['name']:22s} n={r['requests']:4d}/{r['expected']:<4d} TTFT p50 {r['ttft_p50']:7.1f} p99 {r['ttft_p99']:8.1f}  TPOT p50"
              f" {r['tpot_p50']:5.2f} p99 {r['tpot_p99']:6.2f}  {r['req_s']:5.2f} req/s  hit {r['hit_rate']:.3f}  preempt {r['preemptions']:.0f}"
              f"  canary {r['canary_before']}/{r['canary_after']}")
    print("wrote", f"{base}/summary.csv")


def aggregate(a):
    """Across repeats: for every point name and numeric column, mean, std (sample), median, min, max over the
    results/<tag>/<reps>/rep*/<exp>/summary.csv files. One row per (point, column)."""
    import glob, statistics as st
    files = sorted(glob.glob(f"{ROOT}/results/{a.tag}/{a.reps}/rep*/{a.exp}/summary.csv"))
    by = {}
    for f in files:
        for r in csv.DictReader(open(f)):
            by.setdefault(r["name"], []).append(r)
    keep = ("ttft_p50", "ttft_p90", "ttft_p99", "tpot_p50", "tpot_p99", "e2e_p50", "e2e_p99", "req_s", "out_tok_s", "hit_rate",
            "preemptions", "kv_usage_max", "canary_before", "canary_after", "evicted_blocks_est", "tier_hit_tokens_incl_warmup",
            "reload_bytes_incl_warmup", "j_per_mtok", "gpu_mem_peak_mib")
    rows = []
    for name, rs in sorted(by.items()):
        for c in keep:
            v = [float(r[c]) for r in rs if r[c] not in ("", "nan")]
            if not v: continue
            rows.append(dict(name=name, metric=c, n=len(v), mean=st.mean(v), std=st.stdev(v) if len(v) > 1 else 0.0,
                             median=st.median(v), min=min(v), max=max(v)))
    out = f"{ROOT}/results/{a.tag}/{a.reps}/{a.exp}_agg.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        if r["metric"] in ("ttft_p50", "ttft_p99", "tpot_p50", "hit_rate", "req_s"):
            print(f"{r['name']:20s} {r['metric']:9s} n={r['n']} mean {r['mean']:9.3f} +- {r['std']:8.3f}  median {r['median']:9.3f}  [{r['min']:.3f}, {r['max']:.3f}]")
    print("wrote", out, f"({len(files)} repeats)")


def reload(a):
    """Reload trace: join each response (aiperf record, in send order) with its export row (group, phase, n_prefix), then
    per n and phase: median TTFT and cached tokens; fit TTFT = c + n*s/B on the probe phase (offload on: reload from CPU;
    offload off: recompute after eviction). Output: results/<tag>/<exp>/<name>/reload.csv and reload_fit.csv."""
    import statistics as st
    d = f"{ROOT}/results/{a.tag}/{a.exp}/{a.name}"
    ex = [json.loads(l) for l in open(f"{d}/export.jsonl")]
    recs = sorted((json.loads(l) for l in open(f"{d}/aiperf/profile_export.jsonl")), key=lambda r: r["metadata"]["session_num"])
    recs = [r for r in recs if r["metadata"]["session_num"] >= WARM]
    assert len(recs) == len(ex), f"{len(recs)} records vs {len(ex)} exported requests"
    rows = []
    for e, r in zip(ex, recs):
        m = r["metrics"]
        if e["phase"] != "flush":
            assert m["usage_prompt_tokens"]["value"] == e["prompt_tokens"], "send order differs from export order"
        rows.append(dict(group=e["group"], phase=e["phase"], n=e["n_prefix"], prompt_tokens=m["usage_prompt_tokens"]["value"],
                         cached_tokens=m.get("usage_prompt_cache_read_tokens", {}).get("value", 0),
                         ttft_ms=m["time_to_first_token"]["value"]))
    with open(f"{d}/reload.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    s = kv_bytes_per_token(json.load(open(cfg_path(CFG["model"]["config"]))))   # KV bytes per token
    fit, med = [], {}
    for ph in ("warm", "hit", "probe"):
        for n in sorted({r["n"] for r in rows}):
            v = [r for r in rows if r["phase"] == ph and r["n"] == n]
            med[(ph, n)] = st.median(x["ttft_ms"] for x in v)
            print(f"{ph:5s} n={n:5d}  TTFT median {med[(ph, n)]:7.1f} ms  [{min(x['ttft_ms'] for x in v):6.1f}, {max(x['ttft_ms'] for x in v):6.1f}]"
                  f"  cached tokens median {st.median(x['cached_tokens'] for x in v):6.0f} of {st.median(x['prompt_tokens'] for x in v):5.0f}")
    for ph in ("warm", "probe"):
        ns = sorted({r["n"] for r in rows})
        x = [n * s for n in ns]; y = [med[(ph, n)] for n in ns]
        slope, c = st.linear_regression(x, y)
        fit.append(dict(phase=ph, intercept_ms=c, slope_ms_per_MB=slope * 1e6, B_gb_s=1 / slope / 1e6,
                        max_abs_resid_ms=max(abs(yi - c - slope * xi) for xi, yi in zip(x, y))))
        print(f"fit {ph:5s}: TTFT = {c:6.2f} ms + bytes / {1 / slope / 1e6:6.2f} GB/s   (max |resid| {fit[-1]['max_abs_resid_ms']:.2f} ms)")
    with open(f"{d}/reload_fit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fit[0])); w.writeheader(); w.writerows(fit)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["point", "summary", "aggregate", "reload"])
    ap.add_argument("--tag", default=CFG["tag"])
    ap.add_argument("--exp", required=True)
    ap.add_argument("--name")
    ap.add_argument("--trace")
    ap.add_argument("--rate", type=float, default=None, help="requests/s (KV-Bench export --rate)")
    ap.add_argument("--policy", default="global", choices=["off", "global", "tenant"])
    ap.add_argument("--slice", default=":", help="python slice of the exported requests, e.g. 0:100")
    ap.add_argument("--no-canary", action="store_true", help="skip the per-point canary (run it per server session instead)")
    ap.add_argument("--reps", default=CFG["folders"]["serving"], help="aggregate: folder holding rep1..repN")
    ap.add_argument("--discard", type=int, default=0, help="point: leave the first N trace requests out of the statistics")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"point": point, "summary": summary, "aggregate": aggregate, "reload": reload}[a.cmd](a)
