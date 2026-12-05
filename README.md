# Reload or Recompute? When CPU KV-cache offload pays off for tenant-isolated prefix caching in LLM serving

HPC Capstone.

When an LLM server answers a request, it first computes a KV cache for the prompt. If many requests start with the same text
(a system prompt, a shared document), the server can keep that cache and reuse it. GPU memory is small, so old caches get evicted.
When an evicted prefix is needed again there are two choices:

- **reload** it from a copy kept in CPU memory, over PCIe, or
- **recompute** it on the GPU from the text.

This project measures which one is faster and when, on real hardware with vLLM 0.34.0. It also looks at what happens when
each tenant (customer) gets their own private cache for privacy, and it tries a few small changes to vLLM that make a reload faster.

The whole study uses one simple cost model:

- reload time = `T0 + n·s/B`
- recompute time = `C0 + n/R`
- they are equal at `n* = (T0 − C0) / (1/R − s/B)`; for prefixes longer than `n*`, reloading wins

Here `n` is the number of cached tokens, `s` the KV-cache bytes per token, `B` the PCIe bandwidth we actually get,
`R` the prefill speed in tokens per second, and `T0`, `C0` the fixed costs of starting a reload or a recompute.

## Folder structure

```
config/                 all settings in one place
  config.yaml           model, machine, server flags, which experiments to run, where results go
                        ([M] marks values to change for a new model, [G] for a new machine)
  config.py             reads config.yaml for Python (`from config import CFG`) and Bash (`eval "$(python config/config.py)"`)
  model_configs/        the model's Hugging Face config.json; KV bytes per token, FLOPs and weight size are computed from it
  requirements.txt      exact package versions for the vLLM environment (vllm 0.34.0, torch 2.14.0+cu130)
run/                    scripts that drive the experiments
  run_all.sh            the whole single-GPU study, split into named steps (see "Running")
  server.sh             start, stop or check the local vLLM server; refuses to start if GPU memory, RAM or /dev/shm is too small
  preflight.sh, system_baseline.sh, system_baseline_win.ps1   record the machine: GPU, PCIe link, clocks, memory
  canary_gemm.py        a fixed 2-second matrix multiply that shows how fast the GPU is right now; run before and after each experiment
  gpu_log.sh            logs nvidia-smi readings (clock, power, temperature, memory) to a CSV while an experiment runs
  shim/sitecustomize.py adds os.memfd_create, which the uv Python build lacks; vLLM needs it for a CPU cache of 2 GiB or more
dataset/
  generators/build.py   builds the KV-Bench v1 dataset (seed 766); `--check` rebuilds it in a temp folder and must print "identical"
  generators/load.py    checks the dataset, prints statistics, exports one trace as requests ready to send
  data/v1/              the dataset itself, frozen (fingerprint 67c52c0bcb90ef09, listed in manifest.json)
  data/sources/         not in git; build.py downloads the source text here (NLTK's Gutenberg corpus) and checks its hash
measurements/           baseline measurements, before any change
  hardware/             hardware limits: GPU memory bandwidth and fp16 TFLOPS (mem_bw_check.py), CPU↔GPU copy speed
                        (pcie_bench.py, h2d_peak.py), cost of copying many small blocks (block_gather.py),
                        CPU memory bandwidth vs number of threads (host_bw.cpp)
  model_no_server/      the model on its own: plain Hugging Face generate (hf_baseline.py), prefill and decode speed with and
                        without CUDA graphs (prefill_decode.py), reload vs recompute of a real KV cache without vLLM (reload_probe.py)
serving/                experiments against the running vLLM server
  kvbench_aiperf.py     sends one dataset trace to the server with aiperf and summarises it; also fits T0 and B from reload runs
  profile_reload.py     PyTorch profiler trace around one cache hit and one reload from CPU memory
  profile_cached_request.py   PyTorch profiler trace of cached requests, to see where the time of a cache hit goes
optimizations/          one folder per improvement we tried, in the order we tried them
  1_clock_floor/        why a cache hit still takes 26 ms; the GPU clock drops between requests
  2_pinned_tier/        pinned CPU memory crashed under WSL2; fixed by patches 1 and 2
  3_writeback/          a reload waits behind a copy going the other way; patch 3
  4_pipeline/           copy one layer while computing the previous one, tested outside vLLM
  5_hybrid/             recompute the start of the prefix while copying the rest, tested outside vLLM
  6_lmcache/            LMCache's layer-by-layer reload (patch 4); rejected
  7_layerwise_patch5/   our own layer-by-layer reload inside vLLM (patch 5, check patch 6); kept
pp_multigpu/            the same reload question on a rented machine with 4 GPUs, using pipeline parallelism
vllm/
  patches/              our six patches to vLLM 0.34.0 (one is for LMCache 0.5.6)
  upstream/pr61054.diff the vLLM pull request that patch 2 is based on
analysis/
  predict.py            predicted break-even, cache size and response time from the measured B, R and T0
  cache_sim.py          a small model of vLLM's prefix cache and CPU cache that predicts hit rates for each trace (CPU only)
  plots.py              draws every figure into figures/<tag>/, and saves the plotted numbers as CSV next to each one
tests/                  test_predict.py checks the KV-size formula (96 KiB/token for our model);
                        test_isolation.py checks that one tenant can never hit another tenant's cache (needs the server running)
```

## Before you start

- **Run every command from the repository root.** All paths in `config.yaml` and in the scripts are relative to it.
- Results are written to `results/<tag>/` and figures to `figures/<tag>/`. The tag is set in `config.yaml`; it is `mha` for the laptop study.
  Neither folder is in git.
- `bash run/run_all.sh setup` creates two Python environments next to the repository: `../.venv` for vLLM (from `config/requirements.txt`)
  and `../.venv-aiperf` for the aiperf load generator, kept separate so it cannot change vLLM's package versions.
  The LMCache experiment uses a third one, `../.venv-lmcache`. The locations are under `paths:` in `config.yaml`.
- Main machine: RTX 3050 Laptop GPU with 4 GB, PCIe 3.0 x8, Ryzen 7 4800H, Windows with WSL2.
  Model: Qwen1.5-0.5B-Chat in fp16, which stores 96 KiB of KV cache per token.
- `config/config.yaml` holds our laptop's values. On another machine, change everything marked [G], and replace the numbers
  under `predict:` (B, R, decode step time, measured T0) with the ones your own hardware and model steps measure.
- Every measurement follows the same routine: warm up, check the GPU speed before and after, repeat 3 times,
  report the median with min and max, and log GPU telemetry the whole time.

## Dataset: KV-Bench v1

A set of synthetic request traces. Every prompt length is an exact token count for the Qwen tokenizer, so the cache model can
predict hit rates exactly and any difference from the prediction must come from timing, not from caching. The dataset is frozen:
any change would make it v2, and every result row records its fingerprint.

```
python dataset/generators/load.py verify                  # check all 32 files against their stored hashes
python dataset/generators/load.py stats
python dataset/generators/load.py export --trace reload --pool-tokens 14976 [--policy off|global|tenant] [--rate R] --out x.jsonl
python dataset/generators/build.py --check                # rebuild from source; must print "identical" (needs the tokenizer, ~95 s)
```

| Trace | What it tests | Requests |
|---|---|---|
| smoke | the server answers; plain Hugging Face baseline | 20 |
| reload | reload vs recompute: prefixes of 128 to 3072 tokens, 5 of each; each is cached, hit, pushed out of the GPU, then requested again | 120 |
| share-f00, f50, f95, lec | how much prefix sharing helps when 0, 50 or 95 % of the prompt is shared, against the Amdahl limit | 100 each |
| press-k002 … k256, zipf, cyc | what happens when more distinct prefixes are reused than fit in the GPU cache | 108 to 1124 |
| lat-p, lat-d | latency against load, to find where the server saturates | 600 each |
| iso-t01, t04, t16, t64 | 1, 4, 16 or 64 tenants: a shared 800-token system prompt plus each tenant's own 1,000-token document | 600 each |
| mix, edge-* | mixed lengths and edge cases: block boundaries, bursts, a noisy neighbour, unusual text, long outputs | 25 to 600 |

For the tenant traces the cache policy is chosen at export: `off` (no prefix cache), `global` (one cache shared by everyone)
or `tenant` (each tenant only hits its own cache).

## Running

```
bash run/run_all.sh                 # list the steps
bash run/run_all.sh setup           # once per machine: Python environments, vLLM patches, model download (needs internet)
bash run/run_all.sh <step>          # run one step; steps whose output already exists are skipped, so a stopped run can resume
bash run/run_all.sh all             # every step after setup, in order; stops at the first failure
CONFIG=config/other.yaml bash run/run_all.sh <step>      # another model or machine (give it its own tag)
```

| Step | Scripts | What it measures |
|---|---|---|
| machine_check | run/preflight.sh, system_baseline.sh, canary_gemm.py | records the machine and warms the GPU up to a steady temperature |
| hardware_limits | measurements/hardware/ | GPU memory bandwidth and compute, CPU↔GPU copy speed (pinned and normal memory), small-block copies, CPU memory bandwidth |
| model_without_server | measurements/model_no_server/ | Hugging Face baseline, prefill speed, decode speed, CUDA graphs on and off, reload vs recompute without a server |
| predictions, freeze_predictions | analysis/predict.py, cache_sim.py | computes predictions from this machine's own measurements; you then write them up in `analysis/predictions.md` (not included: ours only hold for our laptop), and freeze_predictions saves a read-only, hashed copy. The serving, reload and isolation steps refuse to run until that copy exists, so predictions are always made before the measurements |
| serving | run/server.sh, serving/kvbench_aiperf.py | latency against load, gain from prefix sharing, behaviour when the cache is too small |
| reload | run/server.sh with `--offload`, serving/kvbench_aiperf.py reload | reload vs recompute inside vLLM with no CPU cache, a normal-memory CPU cache and a pinned-memory CPU cache |
| isolation_predictions, isolation_test, isolation | analysis/cache_sim.py, tests/test_isolation.py, serving/kvbench_aiperf.py | that isolation works, what it costs, and how much a CPU cache gives back |
| profiles | serving/profile_reload.py, profile_cached_request.py | profiler traces from inside vLLM |
| ttft_study | optimizations/1_clock_floor/ | where the time of a cache hit goes, and the GPU clock between requests |
| figures | analysis/plots.py | all figures |
| tests | tests/test_predict.py | unit test |

To run the server by hand: `bash run/server.sh start <name> [--offload GiB] [--no-prefix-cache]` and `bash run/server.sh stop`.
It always starts vLLM with these flags:

- `--enable-prefix-caching`, `--kv-cache-metrics`
- `--enable-prompt-tokens-details`, so every response says exactly how many tokens came from the cache
- `--kv-cache-memory-bytes` from config.yaml, which gives a GPU cache of 14,976 tokens on the laptop (vLLM's default gave 4,608)
- `--gpu-memory-utilization 0.78`
- with `--offload`: `--kv-offloading-backend native --kv-offloading-size <GiB>`, a CPU cache of that size

Set `VLLM_KV_OFFLOAD_PIN_MEMORY=1` to put the CPU cache in pinned memory (this needs patches 1 and 2).

## vLLM patches

The patches are in `vllm/patches/`. They apply to an installed vLLM 0.34.0 with:

```
patch -p1 -d "$(python -c 'import vllm, os; print(os.path.dirname(os.path.dirname(vllm.__file__)))')" < vllm/patches/<patch>
```

Patch 4 is the exception: it applies to LMCache 0.5.6 in `.venv-lmcache`. Each patch that changes behaviour is switched on by an
environment variable and is **off by default**. Patch 2 is a bug fix and is always active.

| Patch | What it does | How to switch it on | Used in |
|---|---|---|---|
| 1_pin_offload_region | vLLM turns off pinned memory completely under WSL2. This pins only the CPU cache region. | `VLLM_KV_OFFLOAD_PIN_MEMORY=1` | optimisation 2 and every pinned run |
| 2_pr61054_device_pointers | Fixes the crash with pinned memory: the batched copy gets the GPU-side address of the pinned memory. Taken from vLLM pull request #61054 (`vllm/upstream/pr61054.diff`). | always on | optimisation 2 onwards |
| 3_writeback_schedule | Sends copies from GPU to CPU in small chunks, so a reload does not wait behind one large copy on the GPU's single copy engine. Can also log timestamps for every copy. | `VLLM_KV_OFFLOAD_WB_CHUNK_MB=24`; logging `VLLM_KV_OFFLOAD_DBG=1` | optimisation 3 |
| 4_lmcache056_vllm034 | Makes LMCache 0.5.6 work with vLLM 0.34. | applied in the LMCache environment only | optimisation 6 |
| 5_layerwise_sync_load | Reloads layer by layer: each layer is copied separately, and each layer's attention waits on the GPU only for its own layer, so copying and computing overlap. The CPU never blocks, and steps without a reload keep full CUDA graphs. | `VLLM_KV_OFFLOAD_LAYERWISE=1`, plus `sync_load_budget_bytes` in `--kv-transfer-config` | optimisation 7, multi-GPU run |
| 6_lw_nowait_control | A deliberate break, to check patch 5: it removes the per-layer waits. If the waits matter, outputs must then be wrong. | `VLLM_KV_OFFLOAD_LW_NOWAIT=1` | correctness check of patch 5 |

`pp_multigpu/box_run.sh` applies patches 1, 2, 3, 5 and 6. It checks each one with a dry run first, logs each patch's hash,
and keeps an unpatched copy of vLLM for the `stock` comparison.

## Optimisations

Each one is a before-and-after experiment on the same dataset, model, random seeds and machine. The numbers below come from the
result CSVs and are from the laptop unless stated otherwise.

**CUDA graphs** (no folder of its own: `measurements/model_no_server/prefill_decode.py --graph`). Without graphs, decoding was 7.6 times
slower than the GPU's memory speed allows. The profiler showed why: each forward pass launched 909 small kernels at about 17.6 µs each,
so the CPU, not the GPU, set the pace. Replaying a CUDA graph launches them all at once: prefill of 128 tokens went from 48.9 to 12.4 ms
and one decode step from 49.4 to 7.7 ms. vLLM uses graphs by default, so this explains the baseline rather than changing it.

**Bigger GPU cache** (`server.kv_cache_memory_bytes` in config.yaml). Setting the KV-cache size directly instead of letting vLLM guess
grew the GPU cache from 4,608 to 14,976 tokens on the 4 GB GPU. Kept.

**1_clock_floor.** A cache hit should take about 4 ms but took 26 ms. Scripts: `ttft_client.py` sends one request at a time and times it;
`ttft_probe/` stamps the time at each stage inside vLLM (turn it on with
`SHIM=optimizations/1_clock_floor/ttft_probe HOL_PROBE_DIR=<dir> bash run/server.sh start ...`); `ttft_micro.py` times each stage on its own;
`ttft_timeline.py`, `ttft_summary.py` and `ttft_trace.py` combine and summarise the results.
Found: computing the new tokens costs 16.1 ms plus 65.4 µs per token, and between requests the GPU clock drops to 210–600 MHz.
Keeping the GPU busy (`HOL_KEEPWARM` in `hol_probe.py`) brings the 90th percentile to 33.3 ms but burns about 71 W, so it is a workaround, not a fix.

**2_pinned_tier.** vLLM's reload ran at 2.42 GB/s on a link that can do 6.68 GB/s, because the CPU had to stage normal (pageable) memory first.
Pinned memory would avoid that, but it crashed under WSL2. `repro_batch_copy_registered.py` shows the cause outside vLLM: the batched copy
`cuMemcpyBatchAsync` crashes on pinned (`cudaHostRegister`) memory, while the plain `cudaMemcpyAsync` works. `memcpy_loop_bandwidth.py`,
`d2h.py`, `loop.py` and `lat.py` measure the alternatives. The fix is patches 1 and 2. Run with `VLLM_KV_OFFLOAD_PIN_MEMORY=1 bash run/run_all.sh reload`.
Result: 6.1–6.9 GB/s, and reloading 3,072 tokens dropped from 147.5 to about 91 ms. The break-even still rose from about 222 to 604 tokens,
because the fixed cost of a reload grew (next item).

**3_writeback.** With pinned memory every reload started about 18 ms late. The GPU has a single copy engine that runs copies in order, so a
reload had to wait for a large copy going the other way (saving a cache to CPU) to finish. `hol.py` shows this outside vLLM: a 182 MB copy
in flight delays a 12 MB copy by 20–28 ms. `idle.py`, `idle_poll.py` and `dbg_stats.py` check how the copy engine behaves; the `wb_dbg*.py`
scripts read the per-copy timestamps that patch 3 logs; `wb_compare.py` compares reload times. With patch 3 (`VLLM_KV_OFFLOAD_WB_CHUNK_MB=24`)
the start delay fell from 13.8 ms to 0.1–0.3 ms, but the break-even improved in only 1 of 3 sessions: the run-to-run noise was larger than the gain.

**4_pipeline.** Tested outside vLLM: copy layer i+1 while layer i computes, instead of copying everything first.
`python optimizations/4_pipeline/pipeline_probe.py` runs it; `pipeline_summary.py` compares it with the prediction made beforehand,
`max(L, C) + min(L, C)/24` (L = copy time, C = compute time). It was 1.32–1.70 times faster with bit-identical outputs, and the prediction
was within 9.8 % at all 12 points. This is the idea behind patch 5.

**5_hybrid.** Tested outside vLLM: recompute the first m tokens while copying the rest. `hybrid_probe.py primitives` and `hybrid_probe.py sweep`
measure it, `hybrid_predict*.py` predict it from separately measured parts, `hybrid_summary*.py` compare. At best 1.08 times faster than the
pipeline alone, too little to be worth it.

**6_lmcache.** LMCache, an existing library, has its own layer-by-layer reload.
`bash optimizations/6_lmcache/lmcache_server.sh start <plain|native|sync|lw|off|on> <name>` starts the server (`off` and `on` turn LMCache's
layer-by-layer mode off and on; this needs `.venv-lmcache` with patch 4), and `lmcache_probe.py run --mode off|on --session N` measures it.
Reloads of 3,072 tokens or more were 1.44–1.52 times faster, but every other user's decoding got 1.4–2 times slower, because LMCache's
layer-by-layer mode makes vLLM use piecewise instead of full CUDA graphs. Rejected.

**7_layerwise_patch5.** The same idea built into vLLM itself (patch 5), keeping full CUDA graphs. Start the server with
`lmcache_server.sh start native|sync|lw <name>` (`lw` turns patch 5 on). `decode_load.py --mode <m> --session N [--ds 0,2,4,8]
[--points 3072:170,3072:600] [--k K]` measures the reload time and how much it stalls D other users who are decoding at the same time.
`summarize.py` takes the median over sessions, and `overlap.py <trace_dir>` reads profiler traces to show how much compute overlaps the copy.
Reloads were 1.48–1.87 times faster and other users were not slowed down (0.98–1.01 times). The first token's top-5 log-probabilities
matched unpatched vLLM in 48 of 48 cases; with the waits removed (patch 6) they differed in 23 of 48, which shows the waits are needed. Kept.

## Offloading experiments

**Reload vs recompute** (`run_all.sh reload`). The `reload` trace is run against three servers: no CPU cache (everything is recomputed),
a 4 GiB CPU cache in normal memory, and a 4 GiB CPU cache in pinned memory. `kvbench_aiperf.py reload` fits T0 and B for each run.
For comparison, `measurements/model_no_server/reload_probe.py` measures the same thing without vLLM: there a reload is 5–7 times faster
than recompute at every length.

**Tenant isolation** (`run_all.sh isolation`). The 1-, 4- and 16-tenant traces are run with each policy (off, global, tenant) at 2.9 requests
per second, which is 65 % of the load where the server saturates. Each run has 600 requests (the first 100 only fill the cache and are not
counted) and is repeated 3 times, with and without a 4 GiB CPU cache. `tests/test_isolation.py` checks that a tenant never gets a cache hit
on another tenant's data.

**Several GPUs** (`pp_multigpu/`). With pipeline parallelism each GPU holds some of the layers and has its own PCIe link, so reload bandwidth
should grow with the number of GPUs. `bash pp_multigpu/box_run.sh all` runs the whole plan unattended on the rented machine
(`DRY=1` does a short rehearsal on the laptop). `pp_server.sh start <model> <pp> <tp> <off|native|sync|lw|lwctl|stock> <name>` starts one server;
`pp_tools.py` holds the small tools: copy-engine check, bandwidth with several GPUs copying at once, output check, calibration, predictions,
reading nsys traces, and the summary. To analyse the results: `python pp_multigpu/analyze.py [results/pp]`, then `count.py` and `extra.py`.
Found: 4 GPUs were no faster than 2, because two of the GPUs share one PCIe root complex and each got only 12.5 GB/s when all four copied
at once. Patch 5 made reloads 1.27–1.44 times faster when the new part of the prompt was long.
