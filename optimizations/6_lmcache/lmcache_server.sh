#!/usr/bin/env bash
# lmcache_server.sh: vLLM 0.34 + LMCache 0.5.6 (patched: patches/4_lmcache056_vllm034.patch) from ../.venv-lmcache.
#   bash optimizations/6_lmcache/lmcache_server.sh start <plain|native|sync|lw|off|on> <name>   # log -> results/mha/vllm_logs/<name>.log
#     plain = vLLM, no CPU tier (../.venv); native = vLLM pinned CPU offload (../.venv); sync = native + sync_load_budget_bytes=2e9 (load inside the step); lw = sync + patch 5 layer-wise waits; off / on = LMCache use_layerwise false / true
#   bash optimizations/6_lmcache/lmcache_server.sh stop
# Same server flags as server.sh except: the KV pool is 1.2 GB (12,xxx tokens) so both modes fit without WDDM spill, and
# LMCache keeps KV in a 3 GiB CPU tier (chunk LMC_CHUNK, default 256 tokens; MAXLEN = max model length, default 4096). Both modes run the same library; only use_layerwise differs.
set -uo pipefail
cd "$(dirname "$0")/../.."   # repo root
VENV="$(cd ../.venv-lmcache && pwd)"; export HF_HUB_OFFLINE=1 VLLM_SERVER_DEV_MODE=1 PYTHONPATH="$PWD/run/shim" PYTHONHASHSEED=0
export LMCACHE_LOCAL_CPU=true LMCACHE_MAX_LOCAL_CPU_SIZE=3.0 LMCACHE_CHUNK_SIZE=${LMC_CHUNK:-256} LMCACHE_TRACK_USAGE=false
stop() { pkill -f "[v]llm serve"; for i in $(seq 1 20); do pgrep -f "[v]llm serve" >/dev/null || return 0; sleep 1; done; pkill -9 -f "[v]llm serve"; }
start() {
  local mode=$1 lw=false log=results/mha/vllm_logs/$2.log i conn=() ; stop >/dev/null
  case $mode in true) mode=on ;; false) mode=off ;; esac; [ $mode = on ] && lw=true
  case $mode in plain|native|sync|lw) export PATH="$(cd ../.venv && pwd)/bin:$PATH" ;; *) export PATH="$VENV/bin:$PATH" ;; esac
  case $mode in native|sync|lw) export VLLM_KV_OFFLOAD_PIN_MEMORY=1; conn=(--kv-offloading-backend native --kv-offloading-size 3)
      [ $mode = native ] || conn+=(--kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"sync_load_budget_bytes":2000000000}}')
      [ $mode = lw ] && export VLLM_KV_OFFLOAD_LAYERWISE=1 ;;
    off|on) conn=(--kv-transfer-config "{\"kv_connector\":\"LMCacheConnectorV1\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"use_layerwise\":$lw}}") ;; esac
  local free; free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits); local avail; avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  echo "preflight: GPU free $free MiB (need 3200), host available $avail MiB (need 6000)"
  [ "$free" -ge 3200 ] && [ "$avail" -ge 6000 ] || { echo "FLAG: not enough memory"; return 1; }
  export LMCACHE_USE_LAYERWISE=$lw
  local args=(serve Qwen/Qwen1.5-0.5B-Chat --kv-cache-metrics --max-model-len ${MAXLEN:-4096} --port 8000 --gpu-memory-utilization 0.78
    --kv-cache-memory-bytes ${KVBYTES:-1200000000} --enable-prompt-tokens-details --enable-prefix-caching
    "${conn[@]}" ${EXTRA:-})
  echo "+ mode=$mode vllm ${args[*]}" > "$log"
  setsid nohup taskset -c 0-7 vllm "${args[@]}" >> "$log" 2>&1 < /dev/null &
  for i in $(seq 1 60); do sleep 3; curl -sf localhost:8000/health >/dev/null && { echo "up after $((i*3)) s, mode=$mode"; return 0; }
    pgrep -f "[v]llm serve" >/dev/null || { echo "server died:"; tail -15 "$log"; return 1; }; done
  echo timeout; return 1
}
"$@"
