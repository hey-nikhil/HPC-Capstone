#!/usr/bin/env bash
# run_all.sh: every measurement and analysis of the project, in order. Settings: config.yaml. Results: results/<tag>/.
#   bash run/run_all.sh                 # list the steps
#   bash run/run_all.sh <step> [args]   # one step (or one helper, e.g. serving_rep 1)
#   bash run/run_all.sh all             # all steps after setup, in order; stops at the first failure
#   CONFIG=config/other.yaml bash run/run_all.sh <step>      # another model or machine (give it its own tag)
# A step whose output already exists is skipped, so an interrupted run can be restarted. To redo one, delete its output.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(dirname "$HERE")"; cd "$ROOT" || exit 1
export CONFIG="${CONFIG:-$ROOT/config/config.yaml}"
case "$CONFIG" in /*) ;; *) CONFIG="$ROOT/$CONFIG" ;; esac
VENV="$(sed -n 's/^  venv: *\([^ ]*\).*/\1/p' "$CONFIG")"; PY="$VENV/bin/python"

# 0  setup: two Python environments, the vLLM patches, the model. Once per machine, needs internet.  (~15 min)
setup() {
  local av; av="$(sed -n 's/^  aiperf_venv: *\([^ ]*\).*/\1/p' "$CONFIG")"
  [ -d "$VENV" ] || { uv venv --python 3.11 "$VENV" && uv pip install --python "$VENV" -r config/requirements.txt || return 1; }
  [ -d "$av" ] || { uv venv --python 3.11 "$av" && uv pip install --python "$av" aiperf==0.14.0 || return 1; }
  patch_vllm && "$VENV/bin/hf" download "$("$PY" -c 'import sys; sys.path.insert(0, "config"); import config; print(config.MODEL)')"
}
patch_vllm() {   # vLLM patches 1 2 3 5 6 (each off until its env variable is set; 2 is a bug fix). Patch 4 only if LMCache is installed.
  local sp p lm="$ROOT/../.venv-lmcache"
  sp="$("$PY" -c 'import vllm, os; print(os.path.dirname(os.path.dirname(vllm.__file__)))' 2>/dev/null)" || return 1
  if grep -q VLLM_KV_OFFLOAD_PIN_MEMORY "$sp/vllm/v1/kv_offload/cpu/gpu_worker.py"; then echo "vLLM patches already applied"
  else for p in 1 2 3 5 6; do patch -d "$sp" -p1 < "$(ls "$ROOT"/vllm/patches/${p}_*.patch)" || return 1; done; fi
  [ -x "$lm/bin/python" ] || { echo "LMCache environment $lm not available: not applying patch 4 (only the LMCache experiment needs it)"; return 0; }
  sp="$("$lm/bin/python" -c 'import lmcache, os; print(os.path.dirname(os.path.dirname(lmcache.__file__)))' 2>/dev/null | tail -1)" || return 1
  p="$ROOT/vllm/patches/4_lmcache056_vllm034.patch"
  if patch -d "$sp" -p0 -R --dry-run -s -f < "$p" >/dev/null 2>&1; then echo "LMCache patch already applied"; else patch -d "$sp" -p0 < "$p" || return 1; fi
}

if [ -x "$PY" ]; then C="$("$PY" config/config.py)" || exit 1; eval "$C"; RES="$ROOT/results/$TAG"; mkdir -p "$RES/telemetry"; fi
export PATH="${PATHS_CUDA_BIN:-}:$PATH" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
REPS="$(seq 0 $((${EXPERIMENTS_REPEATS:-3} - 1)))"          # 0 1 2
K="$PY serving/kvbench_aiperf.py"; POINT="$K point --no-canary"
SERVER="bash run/server.sh"

# --- helpers
done_already() { [ -e "$1" ] && echo "skip (exists) ${1#"$ROOT"/}"; }
once()   { local f=$1; shift; done_already "$f" && return 0; mkdir -p "$(dirname "$f")"; "$@"; }
canary() { local l=$1; shift; "$PY" run/canary_gemm.py --label "$l" --out "results/$TAG/canary.csv" "$@" | tail -1; }   # GPU speed right now
logged() { local n=$1 rc; shift; bash run/gpu_log.sh "$RES/telemetry/$n.csv" 500 & local g=$!; "$@"; rc=$?; kill $g; return $rc; }
finished() { local d=$1; shift; rm -rf "$d.partial"; mkdir -p "$d.partial"; "$@" "$d.partial" && mv "$d.partial" "$d"; }   # a folder gets its name only when complete
save()   { local f=$1; shift; "$@" > "$f.tmp" && mv "$f.tmp" "$f"; }            # keep stdout only if the command succeeded
shuffled() { python3 -c "import random,sys; x=sys.argv[2:]; random.Random(int(sys.argv[1])).shuffle(x); print(' '.join(x))" "$@"; }   # order seeded by the repeat number
need_gpu() {     # flag before running: no server up and enough free GPU memory for the standalone steps
  pgrep -f "[v]llm serve" >/dev/null && { echo "FLAG: a vLLM server is running (bash run/server.sh stop)"; return 1; }
  local free; free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | tr -d ' ')
  [ "$free" -ge "$MACHINE_MIN_FREE_GPU_MIB" ] || { echo "FLAG: $free MiB GPU free, need $MACHINE_MIN_FREE_GPU_MIB"; return 1; }
}
pool() { sed -n '1s/.*: \([0-9,]*\) tokens.*/\1/p' "$RES/pool.txt" | tr -d ,; }

# 1  machine check: what this machine is, warm-up to steady temperature  (~5 min)
machine_check() {
  need_gpu || return 1
  once "$RES/machine_check.txt" save "$RES/machine_check.txt" bash run/preflight.sh || return 1
  once "$RES/system_baseline.txt" bash run/system_baseline.sh --no-bench "$RES/system_baseline.txt" || return 1
  once "$RES/telemetry/warmup.csv" logged warmup canary warmup --seconds "$HARDWARE_WARMUP_SECONDS"
}

# 2  hardware limits: GPU bandwidth and TFLOPS, PCIe, block copies, host memory  (~25 min)
hardware_limits() { need_gpu && gpu_ceilings && pcie && pcie_under_load && block_gather && host_memory; }
gpu_ceilings() { done_already "$RES/ceilings.csv" && return 0
  local i; for i in $(seq "$HARDWARE_CEILING_RUNS"); do "$PY" measurements/hardware/mem_bw_check.py --out "results/$TAG/ceilings.csv" || return 1; done; }
pcie() { local D="$RES/$FOLDERS_PCIE"; done_already "$D/overlap_idle.csv" && return 0; canary pcie_before
  once "$D/sweep_idle.csv"   logged pcie_sweep_idle   "$PY" measurements/hardware/pcie_bench.py sweep   --label idle || return 1   # size sweep, pinned / pageable
  once "$D/overlap_idle.csv" logged pcie_overlap_idle "$PY" measurements/hardware/pcie_bench.py overlap --label idle || return 1   # copy while a GEMM runs
  canary pcie_after; }
pcie_under_load() { local D="$RES/$FOLDERS_PCIE"; done_already "$D/overlap_under_canary.csv" && return 0
  canary pcie_under_load --seconds "$HARDWARE_UNDER_LOAD_SECONDS" & local c=$!; sleep 30                            # same test beside a busy, hot GPU
  once "$D/sweep_under_canary.csv" "$PY" measurements/hardware/pcie_bench.py sweep --label under_canary && "$PY" measurements/hardware/pcie_bench.py overlap --label under_canary; local rc=$?
  wait $c; return $rc; }
block_gather() { local l; for l in $HARDWARE_GATHER_LABELS; do
  once "$RES/$FOLDERS_BLOCK_GATHER/block_gather_$l.csv" logged "block_gather_$l" "$PY" measurements/hardware/block_gather.py --label "$l" || return 1; done; }
host_memory() { local D="$RES/$FOLDERS_HOST_MEMORY" k b="$ROOT/measurements/hardware/host_bw"; mkdir -p "$D"                       # OpenMP scaling: stream triad, block gather
  g++ -O3 -march=native -fopenmp measurements/hardware/host_bw.cpp -o "$b" || return 1
  for k in stream gather; do once "$D/$k.csv" save "$D/$k.csv" env OMP_PLACES=cores OMP_PROC_BIND=close "$b" $k "$MACHINE_OMP_MAX_THREADS" || return 1; done; }

# 3  the model without a server: prefill and decode speed, HF baseline + profiles, reload vs recompute of real KV  (~30 min)
model_without_server() { need_gpu && prefill_decode && hf_baseline && reload_probe; }
prefill_decode() { local D="$RES/$FOLDERS_PREFILL_DECODE" c; done_already "$D/decode_graph.csv" && return 0; canary prefill_decode_before
  for c in prefill decode; do
    once "$D/${c}_idle.csv"  logged "${c}_idle"  "$PY" measurements/model_no_server/prefill_decode.py $c --label idle || return 1          # eager kernels
    once "$D/${c}_graph.csv" logged "${c}_graph" "$PY" measurements/model_no_server/prefill_decode.py $c --label graph --graph || return 1 # CUDA graph replay
  done; canary prefill_decode_after; }
hf_baseline() { mkdir -p "$RES/profiles"
  once "$RES/$FOLDERS_HF_BASELINE/hf_baseline.csv" logged hf_baseline "$PY" measurements/model_no_server/hf_baseline.py run || return 1                      # timed, no profiler
  once "$RES/profiles/hf_baseline_kernel_kinds.csv" "$PY" measurements/model_no_server/hf_baseline.py profile || return 1                           # PyTorch profiler
  once "$RES/profiles/hf_baseline_nsys.nsys-rep" nsys profile -t cuda,nvtx,osrt -o "$RES/profiles/hf_baseline_nsys" "$PY" measurements/model_no_server/hf_baseline.py profile --no-torch-prof; }
reload_probe() { local D="$RES/$FOLDERS_RELOAD_PROBE" c; done_already "$D/fit.csv" && return 0; canary reload_probe_before
  for c in reload overlap fit; do once "$D/$c.csv" logged "reload_probe_$c" "$PY" measurements/model_no_server/reload_probe.py $c || return 1; done
  canary reload_probe_after; }

# 4  predictions, before any vLLM run. Then write $PREDICT_FILE by hand and freeze it.  (~10 min, CPU only)
predictions() { local P="$RES/predictions" o g; mkdir -p "$P"
  once "$P/pool_range.txt" save "$P/pool_range.txt" pool_range || return 1
  once "$P/breakeven.csv" "$PY" analysis/predict.py --recompute-csv "results/$TAG/$FOLDERS_RELOAD_PROBE/reload.csv" || return 1
  for g in $PREDICT_TIER_GIB; do local n=cache_sim; [ "$g" = "$OFFLOAD_TIER_GIB" ] || n=cache_sim_cpu$g
    once "$P/$n.csv" "$PY" analysis/cache_sim.py --cpu-gib "$g" --name $n || return 1; done; }
pool_range() { local o; for o in $PREDICT_OVERHEAD_GIB; do echo "== overhead $o GiB"; "$PY" analysis/predict.py --overhead-gib "$o" | grep -v wrote || return 1; done; }
freeze_predictions() { local d; d="$RES/predictions/predictions_frozen_$(date +%Y%m%d).md"     # read-only copy + sha256 = proof of "before the run"
  ls "$RES"/predictions/predictions_frozen_*.md 2>/dev/null && [ "${1:-}" != again ] && { echo "already frozen (freeze_predictions again = freeze today's version too)"; return 0; }
  [ -f "$PREDICT_FILE" ] || { echo "FLAG: $PREDICT_FILE not found. Predictions depend on the machine: write your own from results/$TAG/predictions/ (made by the predictions step), then run freeze_predictions"; return 1; }
  [ "$TAG" = mha ] || grep -q "tag: $TAG" "$PREDICT_FILE" || { echo "FLAG: $PREDICT_FILE has no line 'tag: $TAG': write the predictions for this model first (predict.file)"; return 1; }
  once "$d" cp "$PREDICT_FILE" "$d" && chmod a-w "$d" && sha256sum "$d"; }
check_frozen() { ls "$RES"/predictions/predictions_frozen_*.md >/dev/null 2>&1 || { echo "FLAG: no frozen predictions for tag $TAG: write $PREDICT_FILE, then run freeze_predictions"; return 1; }; }

# 5  serving without offload: load curve, prefix sharing, cache pressure; every repeat sends identical requests  (~45 min per repeat)
serving() { local n; check_frozen && serving_smoke || return 1
  for n in $REPS; do once "$RES/$FOLDERS_SERVING/rep$n/$FOLDERS_CACHE_PRESSURE/summary.csv" serving_rep $n || return 1; done; $SERVER stop; serving_summary; }
serving_smoke() { once "$RES/$FOLDERS_SMOKE/summary.csv" _smoke || return 1                 # does it answer, TPOT at batch 1, measured pool size
  once "$RES/predictions/cache_sim_pool$(pool).csv" "$PY" analysis/cache_sim.py --pools "$(pool)" --blocks "$SERVER_KV_BLOCK_TOKENS" --name "cache_sim_pool$(pool)"; }
_smoke() { $SERVER start smoke --no-prefix-cache && $K point --exp "$FOLDERS_SMOKE" --name smoke_off --trace smoke --policy off && $K summary --exp "$FOLDERS_SMOKE"; }
serving_rep() { local n=$1 e S="$FOLDERS_SERVING/rep$1"; echo "=== serving repeat $n start $(date -Iseconds)"
  $SERVER start serving_rep${n}_off --no-prefix-cache || return 1
  canary serving_rep${n}_off_start; load_curve $n && prefix_sharing_off $n || return 1; canary serving_rep${n}_off_end
  $SERVER start serving_rep${n}_on || return 1
  canary serving_rep${n}_on_start; prefix_sharing_on $n && cache_pressure $n || return 1; canary serving_rep${n}_on_end
  for e in $FOLDERS_LOAD_CURVE $FOLDERS_PREFIX_SHARING $FOLDERS_CACHE_PRESSURE; do $K summary --exp $S/$e > /dev/null || return 1; done
  echo "=== serving repeat $n end $(date -Iseconds)"; }
ref() { $POINT --exp "$1" --name "$2" --trace "$EXPERIMENTS_REF_TRACE" --rate "$EXPERIMENTS_REF_RATE" --slice "$EXPERIMENTS_REF_SLICE" --policy "$3"; }   # same light point at start and end: drift check
load_curve() { local X="$FOLDERS_SERVING/rep$1/$FOLDERS_LOAD_CURVE" p r a b                # TTFT and TPOT vs request rate, cache off
  ref $X ref_start off || return 1
  for p in $(shuffled $1 $EXPERIMENTS_LOAD_CURVE decode); do
    if [ $p = decode ]; then $POINT --exp $X --name latd_r$EXPERIMENTS_LOAD_CURVE_DECODE_RATE --trace lat-d --rate $EXPERIMENTS_LOAD_CURVE_DECODE_RATE --policy off --slice $EXPERIMENTS_LOAD_CURVE_DECODE_SLICE || return 1; continue; fi
    IFS=: read -r r a b <<< "$p"; $POINT --exp $X --name latp_r$r --trace lat-p --rate $r --policy off --slice $a:$b || return 1
  done; }
prefix_sharing_off() { local t; for t in $(shuffled $1 $EXPERIMENTS_SHARING_TRACES); do    # shared-prefix traces, cache off
    $POINT --exp $FOLDERS_SERVING/rep$1/$FOLDERS_PREFIX_SHARING --name ${t}_off --trace $t --rate $EXPERIMENTS_RATE --policy off || return 1; done
  ref $FOLDERS_SERVING/rep$1/$FOLDERS_LOAD_CURVE ref_end off; }
prefix_sharing_on() { local X="$FOLDERS_SERVING/rep$1/$FOLDERS_PREFIX_SHARING" t           # same traces, cache on
  ref $X ref_start_on global || return 1
  for t in $(shuffled $1 $EXPERIMENTS_SHARING_TRACES); do $POINT --exp $X --name ${t}_on --trace $t --rate $EXPERIMENTS_RATE --policy global || return 1; done; }
cache_pressure() { local t; for t in $(shuffled $1 $EXPERIMENTS_PRESSURE_TRACES); do       # hit rate vs number of distinct prefixes
    $POINT --exp $FOLDERS_SERVING/rep$1/$FOLDERS_CACHE_PRESSURE --name $t --trace $t --rate $EXPERIMENTS_RATE --policy global || return 1; done
  ref $FOLDERS_SERVING/rep$1/$FOLDERS_PREFIX_SHARING ref_end_on global; }
serving_summary() { local e; for e in $FOLDERS_LOAD_CURVE $FOLDERS_PREFIX_SHARING $FOLDERS_CACHE_PRESSURE; do $K aggregate --exp $e --reps $FOLDERS_SERVING || return 1; done; }

# 6  reload vs recompute in vLLM: evict a prefix, send it again; 3 cases x 3 runs  (~15 min per run)
reload() { local r; check_frozen || return 1
  reload_case $FOLDERS_RELOAD_RECOMPUTE || return 1                                         # no CPU tier: recompute
  reload_case $FOLDERS_RELOAD_PAGEABLE --offload $OFFLOAD_TIER_GIB || return 1              # CPU tier, pageable memory
  VLLM_KV_OFFLOAD_PIN_MEMORY=$OFFLOAD_PIN_MEMORY reload_case $FOLDERS_RELOAD_PINNED --offload $OFFLOAD_TIER_GIB || return 1   # CPU tier, pinned
  $SERVER stop; }
reload_case() { local name=$1 r; shift; done_already "$RES/$FOLDERS_RELOAD/${name}_r$EXPERIMENTS_REPEATS/reload_fit.csv" && return 0
  $SERVER start "$name" "$@" || return 1
  for r in $(seq "$EXPERIMENTS_REPEATS"); do $K point --exp $FOLDERS_RELOAD --name ${name}_r$r --trace reload --policy global && $K reload --exp $FOLDERS_RELOAD --name ${name}_r$r || return 1; done; }

# 7  isolation: the test (no cross-tenant hit), then the cost per policy, then what the CPU tier recovers  (~75 min per repeat)
isolation_predictions() { local m B T; for m in pinned pageable; do                         # put the reload fits in config.yaml first
    [ $m = pinned ] && { B=$PREDICT_MEASURED_PINNED_B_GB_S; T=$PREDICT_MEASURED_PINNED_T0_MS; } || { B=$PREDICT_MEASURED_PAGEABLE_B_GB_S; T=$PREDICT_MEASURED_PAGEABLE_T0_MS; }
    once "$RES/predictions/cache_sim_measured_$m.csv" "$PY" analysis/cache_sim.py --pools "$(pool)" --blocks $SERVER_KV_BLOCK_TOKENS --B $B --T0 $T --name cache_sim_measured_$m || return 1; done; }
isolation_test() { local f="$RES/$FOLDERS_RELOAD/isolation_test_pinned_tier.txt"; once "$f" _isolation_test "$f"; }
_isolation_test() { VLLM_KV_OFFLOAD_PIN_MEMORY=$OFFLOAD_PIN_MEMORY $SERVER start isolation_test --offload $OFFLOAD_TIER_GIB && save "$1" "$PY" -m pytest -q -s tests/test_isolation.py; }
isolation() { local n; check_frozen || return 1
  for n in $REPS; do once "$RES/$FOLDERS_ISOLATION/rep$n/$FOLDERS_ISOLATION_PAGEABLE/summary.csv" isolation_rep $n || return 1; done; $SERVER stop; isolation_summary; }
isolation_rep() { echo "=== isolation repeat $1 start $(date -Iseconds)"; isolation_no_tier $1 && isolation_pinned $1 && isolation_pageable $1; local rc=$?; echo "=== end $(date -Iseconds)"; return $rc; }
isolation_no_tier() { local X=$FOLDERS_ISOLATION/rep$1/$FOLDERS_ISOLATION_NO_TIER
  isolation_session rep${1}_no_tier_off $X off "$EXPERIMENTS_ISOLATION_TRACES" $1 --no-prefix-cache &&
  isolation_session rep${1}_no_tier_on $X "global tenant" "$EXPERIMENTS_ISOLATION_TRACES" $1 && $K summary --exp $X; }
isolation_pinned() { local X=$FOLDERS_ISOLATION/rep$1/$FOLDERS_ISOLATION_PINNED
  VLLM_KV_OFFLOAD_PIN_MEMORY=$OFFLOAD_PIN_MEMORY isolation_session rep${1}_pinned $X "global tenant" "$EXPERIMENTS_ISOLATION_TRACES" $1 --offload $OFFLOAD_TIER_GIB && $K summary --exp $X; }
isolation_pageable() { local X=$FOLDERS_ISOLATION/rep$1/$FOLDERS_ISOLATION_PAGEABLE
  isolation_session rep${1}_pageable $X "global tenant" "$EXPERIMENTS_ISOLATION_PAGEABLE_TRACES" $1 --offload $OFFLOAD_TIER_GIB && $K summary --exp $X; }
isolation_session() { local name=isolation_$1 X=$2 pols=$3 trs=$4 n=$5 t p tp pts=""; shift 5   # one server start, its points in shuffled order, canary before and after
  $SERVER start $name "$@" || return 1; canary ${name}_start
  for t in $trs; do for p in $pols; do pts="$pts $t:$p"; done; done
  for tp in $(shuffled $n $pts); do IFS=: read -r t p <<< "$tp"
    $POINT --exp $X --name ${t}_$p --trace $t --policy $p --rate $EXPERIMENTS_RATE --discard $EXPERIMENTS_ISOLATION_DISCARD || return 1; done
  canary ${name}_end; }
isolation_summary() { local e; for e in $FOLDERS_ISOLATION_NO_TIER $FOLDERS_ISOLATION_PINNED $FOLDERS_ISOLATION_PAGEABLE; do $K aggregate --exp $e --reps $FOLDERS_ISOLATION || return 1; done; }

# 8  profiles: PyTorch profiler inside vLLM around one cached request and one CPU reload  (~10 min)
profiles() { profile_reload pageable 0 && profile_reload pinned $OFFLOAD_PIN_MEMORY && profile_cached_request; local rc=$?; $SERVER stop; return $rc; }
profiled_server() { export EXTRA="--profiler-config {\"profiler\":\"torch\",\"torch_profiler_dir\":\"$1\",\"torch_profiler_with_stack\":false,\"torch_profiler_use_gzip\":false,\"torch_profiler_record_shapes\":true}"
  shift; $SERVER start "$@"; local rc=$?; unset EXTRA; return $rc; }                       # the trace folder must not contain a space: record in /tmp, then move
profile_reload() { once "$RES/profiles/reload_$1" _profile_reload "$@"; }
_profile_reload() { local d x="$RES/$FOLDERS_RELOAD/${FOLDERS_RELOAD_PAGEABLE}_r1/export.jsonl"; [ -e "$x" ] || { echo "FLAG: run the reload step first (needs $x)"; return 1; }
  d=$(mktemp -d /tmp/vllm_prof.XXXX)
  VLLM_KV_OFFLOAD_PIN_MEMORY=$2 profiled_server "$d" profile_reload_$1 --offload $OFFLOAD_TIER_GIB &&
  "$PY" serving/profile_reload.py "$x" && $SERVER stop && mv "$d" "$RES/profiles/reload_$1"; }
profile_cached_request() { once "$RES/profiles/cached_request" _profile_cached_request; }
_profile_cached_request() { local d; d=$(mktemp -d /tmp/vllm_prof.XXXX)
  profiled_server "$d" profile_cached_request && "$PY" serving/profile_cached_request.py 1024 170 && $SERVER stop && mv "$d" "$RES/profiles/cached_request" || return 1
  local t; for t in "$RES"/profiles/cached_request/rank0*.json*; do "$PY" optimizations/1_clock_floor/ttft_trace.py "$t"; done; }

# 9  TTFT study: where the time of a cached request goes, and what an idle GPU clock costs  (~15 min)
ttft_study() { ttft_parts && ttft_timeline && ttft_idle_gaps; local rc=$?; $SERVER stop; return $rc; }
ttft_parts() { local D="$RES/$FOLDERS_TTFT_STUDY"; mkdir -p "$D"                           # tokenizer, hashing, HTTP, GPU wake-up, each alone
  once "$D/micro_gpu.json" "$PY" optimizations/1_clock_floor/ttft_micro.py gpu --out "$D" && once "$D/micro_cpu.json" taskset -c $CLIENT_CORES "$PY" optimizations/1_clock_floor/ttft_micro.py cpu --out "$D"; }
ttft_client() { taskset -c $CLIENT_CORES "$PY" optimizations/1_clock_floor/ttft_client.py "$@"; }
ttft_timeline() { once "$RES/$FOLDERS_TTFT_STUDY/run1" finished "$RES/$FOLDERS_TTFT_STUDY/run1" _ttft_timeline; }
_ttft_timeline() { local D=$1 n                                                            # timestamps through client, API server, engine, worker
  HOL_PROBE_DIR="$D" HOL_CUDA_EVENTS=1 SHIM="$ROOT/optimizations/1_clock_floor/ttft_probe" $SERVER start ttft_timeline || return 1
  ttft_client --out "$D" --new 1,170,512 --reps 40 --label gap0 && ttft_client --out "$D" --reps 40 --gap-ms 300 --label gap300 && ttft_client --out "$D" --reps 40 --as text --label text0 || return 1
  for n in 1 170 512; do "$PY" optimizations/1_clock_floor/ttft_timeline.py "$D" --label gap0 --new $n; done; }
ttft_idle_gaps() { once "$RES/$FOLDERS_TTFT_STUDY/run4_base" finished "$RES/$FOLDERS_TTFT_STUDY/run4_base" _ttft_idle_gaps; }
_ttft_idle_gaps() { local D=$1 g a b s; mkdir -p "$D"; $SERVER start ttft_idle_gaps || return 1   # same request after 0-1000 ms of idle, then random arrivals
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader -lms 100 -i 0 > "$D/clocks.csv" & s=$!
  for g in "0 30" "30 30" "100 30" "300 30" "1000 20"; do read -r a b <<< "$g"; ttft_phase "$D" g$a --gap-ms $a --reps $b || { kill $s; return 1; }; done
  ttft_phase "$D" poiss --gap-ms 345 --poisson --reps 150; local rc=$?; kill $s; "$PY" optimizations/1_clock_floor/ttft_summary.py "$D"; return $rc; }
ttft_phase() { local D=$1 l=$2 t; shift 2; t=$(date +%s.%N); ttft_client --out "$D" --label $l "$@" && echo "$l $t $(date +%s.%N)" >> "$D/phases.txt"; }

# 10 figures: figures/<tag>/*.png, each with the plotted points as .csv  (~1 min, CPU only)
figures() { "$PY" analysis/plots.py all; }

# 11 unit tests (CPU only)
tests() { "$PY" -m pytest -q tests/test_predict.py; }

STEPS="machine_check hardware_limits model_without_server predictions freeze_predictions serving reload isolation_predictions isolation_test isolation profiles ttft_study figures tests"
all() { local s; for s in $STEPS; do echo "##### $s $(date -Iseconds)"; "$s" || { echo "STOPPED at $s"; $SERVER stop; return 1; }; done; }
list() { echo "config $CONFIG, tag ${TAG:-?}. Steps (after setup):"; printf '  %s\n' $STEPS; }

"${@:-list}"
