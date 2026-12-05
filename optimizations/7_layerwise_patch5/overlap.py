# overlap.py: from vLLM torch-profiler traces (one reload per trace): when the load copy and the kernels run on the GPU.
# Usage: python overlap.py <trace_dir_root>   (tr_<mode>/rank0.*.json.gz; 3 traces new=600 then 3 traces new=170)
import csv, glob, gzip, json, statistics as st, sys
rows = []
for m in ("native", "sync", "lw"):
    for i, f in enumerate(sorted(glob.glob(f"{sys.argv[1]}/tr_{m}/rank0.*.json.gz"))):
        g = [e for e in json.load(gzip.open(f))["traceEvents"] if e.get("cat") in ("gpu_memcpy", "kernel", "gpu_memset")]
        L = sorted([(e["ts"], e["ts"] + e["dur"]) for e in g if e["cat"] == "gpu_memcpy" and "HtoD" in e["name"] and e["args"].get("bytes", 0) > 1e6])   # CPU->GPU only (a store of the suffix may follow)
        K = sorted([(e["ts"], e["ts"] + e["dur"], e["name"]) for e in g if e["cat"] == "kernel"])
        attn = [k for k in K if "flash_fwd" in k[2]][-24:]           # last step with 24 attention kernels = the prefill of the reload
        first = [k for k in K if k[1] <= attn[0][1] and k[0] >= L[0][0] - 30000]
        l0, l1 = L[0][0], L[-1][1]
        k0 = min(k[0] for k in first) if first else attn[0][0]; k1 = max(k[1] for k in K)
        K = [k for k in K if k[1] > k0]
        busy = [(a, b) for a, b, _ in K]
        ov = sum(max(0, min(b, e) - max(a, s)) for a, b in busy for s, e in L) / 1e3          # kernels run on one stream, so no double count
        # per layer (lw): attention start minus that layer's load end; >= 0 means the wait worked
        lag = [(attn[j][0] - L[j][1]) / 1e3 for j in range(24)] if len(L) == 24 else []
        rows.append(dict(mode=m, new=600 if i < 3 else 170, rep=i % 3, load_ms=round((l1 - l0) / 1e3, 1), copy_busy_ms=round(sum(b - a for a, b in L) / 1e3, 1),
            compute_span_ms=round((k1 - k0) / 1e3, 1), kernel_busy_ms=round(sum(b - a for a, b in busy) / 1e3, 1), overlap_ms=round(ov, 1),
            kernel_start_minus_load_start=round((k0 - l0) / 1e3, 1), total_span_ms=round((max(k1, l1) - min(k0, l0)) / 1e3, 1), min_lag_ms=round(min(lag), 2) if lag else ""))
with open("results/mha/layerwise_trace/overlap.csv", "w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
