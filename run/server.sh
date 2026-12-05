#!/usr/bin/env bash
# server.sh: start / stop / status of the local vLLM server, settings from config.yaml. Each function runs alone.
#   bash run/server.sh start <name> [--offload GiB] [--no-prefix-cache]   # log -> results/<tag>/vllm_logs/<name>.log, waits for /health
#   bash run/server.sh stop | status
#   bash run/server.sh preflight [--offload GiB]          # resource check only (start runs it first)
# Env: VLLM_KV_OFFLOAD_PIN_MEMORY=1 pins the CPU tier (patches/), EXTRA = more vllm flags, SHIM = another sitecustomize folder
# (optimizations/1_clock_floor/ttft_probe). The "[v]llm" pattern keeps pkill from matching this shell itself.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(dirname "$HERE")"; cd "$ROOT" || exit 1
VENV="$(sed -n 's/^  venv: *\([^ ]*\).*/\1/p' "${CONFIG:-$ROOT/config/config.yaml}")"
CFG_SH="$("$VENV/bin/python" config/config.py)" || exit 1; eval "$CFG_SH"
RES="$ROOT/results/$TAG"; LOGS="$RES/vllm_logs"; HEALTH="localhost:$SERVER_PORT/health"
export PATH="$(cd "$VENV/bin" && pwd):$PATH" HF_HUB_OFFLINE=1
export VLLM_SERVER_DEV_MODE=1   # opens POST /reset_prefix_cache (clean cache per point); local server only
export PYTHONPATH="${SHIM:-$HERE/shim}"   # adds os.memfd_create (CPU tier >= 2 GiB); see shim/sitecustomize.py

preflight() {   # refuse to start when resources are short: flag and fix before running. Args = start args.
  local tier=0 a prev=""; for a in "$@"; do [ "$prev" = --offload ] && tier=$a; prev=$a; done
  local tot used free need avail needh shm
  read -r tot used < <(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i 0 | tr -d ' ' | tr ',' ' ')
  free=$((tot - used)); need=$(python3 -c "print(int($SERVER_GPU_UTIL * $tot))")
  avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); needh=$(python3 -c "print(int(($tier * 1.074 + 2) * 1024))")
  shm=$(df -m --output=avail /dev/shm | tail -1 | tr -d ' ')     # vLLM keeps the CPU tier in /dev/shm
  echo "preflight: GPU free $free MiB (need $need for gpu_util $SERVER_GPU_UTIL); host available $avail MiB (need $needh: tier $tier GiB + 2 GiB); /dev/shm free $shm MiB (need $((tier * 1024)))"
  [ "$free" -ge "$need" ] || { echo "FLAG: not enough free GPU memory: close GPU apps (on WSL2, Windows' nvidia-smi lists them)"; return 1; }
  [ "$avail" -ge "$needh" ] || { echo "FLAG: not enough host RAM for a $tier GiB CPU tier"; return 1; }
  [ "$shm" -ge $((tier * 1024)) ] || { echo "FLAG: /dev/shm too small for a $tier GiB tier: sudo mount -o remount,size=8G /dev/shm"; return 1; }
}

start() {
  local name=$1 log i; shift; mkdir -p "$LOGS"; log="$LOGS/$name.log"
  stop >/dev/null; preflight "$@" || return 1
  local args=(serve "$MODEL_ID" --kv-cache-metrics --max-model-len "$MODEL_MAX_LEN" --port "$SERVER_PORT"
              --gpu-memory-utilization "$SERVER_GPU_UTIL" --enable-prompt-tokens-details)   # details: cached tokens per response
  [ -n "$SERVER_KV_CACHE_MEMORY_BYTES" ] && args+=(--kv-cache-memory-bytes "$SERVER_KV_CACHE_MEMORY_BYTES")
  local prefix=--enable-prefix-caching
  while [ $# -gt 0 ]; do case "$1" in
    --offload) args+=(--kv-offloading-backend native --kv-offloading-size "$2"); shift 2 ;;
    --no-prefix-cache) prefix=--disable-prefix-caching; shift ;;
    *) echo "unknown arg: $1"; return 1 ;;
  esac; done
  args+=("$prefix" $SERVER_EXTRA ${EXTRA:-})
  echo "+ vllm ${args[*]}" > "$log"
  setsid nohup taskset -c "$SERVER_CORES" vllm "${args[@]}" >> "$log" 2>&1 < /dev/null &
  for i in $(seq 1 72); do
    sleep 5
    if curl -sf "$HEALTH" >/dev/null; then
      echo "up after $((i * 5)) s"; grep -E "^\+ vllm|GPU KV cache size" "$log"
      { echo "$name"; head -1 "$log"; grep -o "GPU KV cache size: [0-9,]* tokens" "$log"
        echo "env VLLM_WSL2_ENABLE_PIN_MEMORY=${VLLM_WSL2_ENABLE_PIN_MEMORY:-unset} VLLM_KV_OFFLOAD_PIN_MEMORY=${VLLM_KV_OFFLOAD_PIN_MEMORY:-unset} (vllm/patches)"; } > "$LOGS/current.txt"
      [ -f "$RES/pool.txt" ] || grep -o "GPU KV cache size: [0-9,]* tokens" "$log" | head -1 > "$RES/pool.txt"   # measured pool, used by every export
      return 0
    fi
    pgrep -f "[v]llm serve" >/dev/null || { echo "server died; tail of $log:"; tail -20 "$log"; return 1; }
  done
  echo "timeout"; return 1
}

stop() {
  pkill -f "[v]llm serve"
  local i; for i in $(seq 1 30); do pgrep -f "[v]llm serve" >/dev/null || { echo stopped; return 0; }; sleep 1; done
  pkill -9 -f "[v]llm serve"; echo "killed"
}

status() { pgrep -af "[v]llm serve" | cut -c1-200 || echo "not running"; curl -sf "$HEALTH" >/dev/null && echo healthy; }

"$@"
