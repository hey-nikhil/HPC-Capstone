#!/usr/bin/env bash
# pp_server.sh: vLLM 0.34.0 server for the pipeline-parallel (PP) reload run on several GPUs.
#   bash pp_multigpu/pp_server.sh start <model> <pp> <tp> <mode> <name>    # log -> results/pp/logs/<name>.log
#   bash pp_multigpu/pp_server.sh stop
# mode: off    = no CPU tier (a prefix evicted from the GPU is recomputed)
#       native = CPU tier, async loads (vLLM default)
#       sync   = native + sync_load_budget_bytes (load inside the step that needs it)
#       lw     = sync + patch 5 (per-layer GPU waits instead of one host wait)
#       lwctl  = lw with the per-layer waits skipped (patch 6): negative control for the exactness check, never timed
#       stock  = native on UNPATCHED vLLM (pristine copy in $STOCK_DIR, put first on PYTHONPATH)
# Env knobs (defaults in brackets): BLOCKS [160] GPU KV blocks of 64 tokens, the same at every N so hit rates match;
#   OFFLOAD_GIB [32] CPU tier, total; GPUS [0..pp*tp-1]; STOCK_DIR [/opt/vllm-stock]; EXTRA [] more vllm flags;
#   PREFIX [] runs before vllm (the traces phase sets `nsys launch ...`);
#   GPU_UTIL [0.9] and HOST_MARGIN_GIB [16] exist only so the laptop (4 GB GPU, 7.5 GB RAM) can run the same script.
set -uo pipefail
cd "$(dirname "$0")/.."
PIDF=results/pp/logs/server.pid    # setsid gives the server its own process group; killing that group also kills its PP/TP workers
stop() { if [ -f $PIDF ]; then local p; p=$(cat $PIDF); kill -- -$p 2>/dev/null
    for i in $(seq 1 30); do kill -0 $p 2>/dev/null || break; sleep 1; done; kill -9 -- -$p 2>/dev/null; rm -f $PIDF; fi
  pkill -9 -f '^VLLM::' 2>/dev/null   # PP workers can outlive the group kill (box 2026-12-03: VLLM::Worker_PP2 kept 8.7 GB)
  for i in $(seq 1 30); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000' | wc -l)" = 0 ] && return 0; sleep 2; done
  echo "stop: a GPU still uses > 2000 MiB after 60 s"; return 1; }
start() {
  local model=$1 pp=$2 tp=$3 mode=$4 name=$5 conn=() i; mkdir -p results/pp/logs; stop
  local blocks=${BLOCKS:-160} n=$(( $2 * $3 )); local log=results/pp/logs/$name.log
  export CUDA_VISIBLE_DEVICES=${GPUS:-$(seq -s, 0 $((n - 1)))}
  export VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0      # dev mode = POST /reset_prefix_cache; fixed hash seed = same block hashes every run
  unset VLLM_KV_OFFLOAD_LAYERWISE VLLM_KV_OFFLOAD_PIN_MEMORY VLLM_KV_OFFLOAD_LW_NOWAIT
  local sync='{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"sync_load_budget_bytes":8000000000}}'
  case $mode in    # 8e9 B per GPU covers the largest reload per GPU: 7B at N=1, 8192 tokens = 4.3 GB
    off) ;;
    native|stock) conn=(--kv-offloading-backend native --kv-offloading-size ${OFFLOAD_GIB:-32}) ;;
    sync|lw|lwctl) conn=(--kv-offloading-backend native --kv-offloading-size ${OFFLOAD_GIB:-32} --kv-transfer-config "$sync") ;;
    *) echo "unknown mode $mode"; return 1 ;;
  esac
  [ $mode = lw ] || [ $mode = lwctl ] && export VLLM_KV_OFFLOAD_LAYERWISE=1
  [ $mode = lwctl ] && export VLLM_KV_OFFLOAD_LW_NOWAIT=1
  [ $mode != off ] && [ $mode != stock ] && export VLLM_KV_OFFLOAD_PIN_MEMORY=1      # patch 1; a no-op where vLLM already pins
  [ $mode = stock ] && export PYTHONPATH="${STOCK_DIR:-/opt/vllm-stock}${PYTHONPATH:+:$PYTHONPATH}"
  # preflight: every chosen GPU idle, enough host memory for the CPU tier (+HOST_MARGIN_GIB for weights in flight and the OS)
  local busy; busy=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000' | wc -l)
  local avail; avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo); local need=$(( ${OFFLOAD_GIB:-32} + ${HOST_MARGIN_GIB:-16} ))
  echo "preflight: GPUs $CUDA_VISIBLE_DEVICES, busy $busy (need 0); host available ${avail} GiB (need $need)"
  [ "$busy" -eq 0 ] && [ "$avail" -ge "$need" ] || { echo "FLAG: GPU busy or host memory short"; return 1; }
  # same flags at every N: pool fixed by --num-gpu-blocks-override; capture sizes stop at 32 as on the laptop, so reload
  # steps (thousands of tokens) never run as FULL CUDA graphs and patch 5's per-layer hooks run; max len = one block less than the pool (vLLM refuses a max len that needs every block)
  local args=(serve "$model" -pp "$pp" -tp "$tp" --port 8000 --block-size 64 --num-gpu-blocks-override "$blocks"
    --max-model-len $(( (blocks - 1) * 64 )) --gpu-memory-utilization ${GPU_UTIL:-0.9} --max-cudagraph-capture-size 32
    --enable-prefix-caching --enable-prompt-tokens-details --kv-cache-metrics "${conn[@]}" ${EXTRA:-})
  { echo "+ mode=$mode GPUS=$CUDA_VISIBLE_DEVICES LAYERWISE=${VLLM_KV_OFFLOAD_LAYERWISE:-} NOWAIT=${VLLM_KV_OFFLOAD_LW_NOWAIT:-} PIN=${VLLM_KV_OFFLOAD_PIN_MEMORY:-} PYTHONPATH=${PYTHONPATH:-}"
    echo "+ ${PREFIX:-} vllm ${args[*]}"; } > "$log"
  setsid nohup ${PREFIX:-} vllm "${args[@]}" >> "$log" 2>&1 < /dev/null & local pid=$!; echo $pid > $PIDF
  for i in $(seq 1 200); do sleep 3; curl -sf localhost:8000/health >/dev/null && { echo "up after $((i*3)) s, mode=$mode pp=$pp tp=$tp"; return 0; }
    kill -0 $pid 2>/dev/null || { echo "server died:"; tail -20 "$log"; return 1; }; done
  echo "timeout after 600 s"; tail -20 "$log"; return 1
}
"$@"
