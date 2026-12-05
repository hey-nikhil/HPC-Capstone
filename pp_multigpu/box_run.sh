#!/usr/bin/env bash
# box_run.sh: the whole PP + CPU KV reload run on the rented 4-GPU box.
# Every phase is a function and runs alone; `all` runs them in order, skips phases that
# are done (results/pp/done/<phase>), and stops with exit 2 at a failed gate (NOGO). Status line: results/pp/status.txt
#
#   bash pp_multigpu/box_run.sh all                # setup accept copy_engines multi_gpu_copy smoke predict matrix1 matrix2 matrix3 traces summary
#   bash pp_multigpu/box_run.sh <phase>            # one phase, e.g. matrix 2
#   DRY=1 bash pp_multigpu/box_run.sh all          # laptop rehearsal: 0.5B model, PP=1 only, tiny workload, no installs
#
# Fixed design (do not change during the run): cells below; same server flags at every N (pp_multigpu/pp_server.sh);
# 3 sessions = 3 fresh server starts per cell in a different random order each time; KV-Bench subset in session 1.
set -uo pipefail
cd "$(dirname "$0")/.."                                       # repo root
R=results/pp; [ "${DRY:-0}" = 1 ] && R=results/pp_dry; R=${RES_DIR:-$R}; mkdir -p $R/done $R/logs $R/env
SLOG=results/pp/logs                                          # pp_server.sh writes server logs here
command -v python >/dev/null || python() { python3 "$@"; }      # Ubuntu images often ship only python3
Q7=Qwen/Qwen1.5-7B-Chat; Q14=Qwen/Qwen1.5-14B-Chat
if [ "${DRY:-0}" = 1 ]; then                                  # laptop: 1 small GPU, 7.5 GB RAM
  export BLOCKS=64 OFFLOAD_GIB=2 GPU_UTIL=0.78 HOST_MARGIN_GIB=2 HF_HUB_OFFLINE=1 PATH="$(cd ../.venv && pwd)/bin:$PATH"
  CELLS="q05_off_pp1 q05_native_pp1 q05_sync_pp1 q05_lw_pp1"; CONTROL=q05_lwctl_pp1; REF=q05_native_pp1
  POINTS_A=1024:64,3072:64; POINTS_B=3072:170; DS_A=0,2; ROUNDS=1; SESSIONS="1 2"; NGPU_NEED=1; TRACE_POINT=3072:64
  TRACE_CELLS="q05_lw_pp1"; G1_SETS="0"; POOL=4096; CALIB=2048:64,2048:600
else
  export BLOCKS=${BLOCKS:-160} OFFLOAD_GIB=${OFFLOAD_GIB:-48}   # 48 GiB: 6 stored 8192-token prefixes of the 14B = 42 GB
  # 16 GB GPUs (offer 48731329): 7B weights are 15.4 GB, so the 7B runs at PP 2 and 4 only
  CELLS="q7_off_pp2 q7_off_pp4 q7_native_pp2 q7_native_pp4 q7_sync_pp2 q7_sync_pp4
         q7_lw_pp2 q7_lw_pp4 q7_native_tp4 q7_stock_pp4 q14_off_pp4 q14_native_pp4 q14_sync_pp4 q14_lw_pp4"
  CONTROL="q7_lwctl_pp4 q14_lwctl_pp4"; REF=q7_native_pp2
  POINTS_A=4096:600,8192:64; POINTS_B=1024:64,4096:64,8192:600   # A at D=0 and 4 users; B at D=0 only (8192+600 + 4 users > 10,176 max)
  DS_A=0,4; ROUNDS=${ROUNDS:-1}; SESSIONS="1 2"; NGPU_NEED=4; TRACE_POINT=8192:64   # 1 round = 6 reloads per point per session
  TRACE_CELLS="q7_native_pp2 q7_lw_pp2 q7_native_pp4 q7_sync_pp4 q7_lw_pp4 q14_lw_pp4"
  G1_SETS="0 1 2 3 0,1 2,3 0,2 1,3 0,1,2,3"; POOL=$(( BLOCKS * 64 )); CALIB=4096:64,4096:600
fi
log() { echo "$(date +%H:%M:%S) $*" | tee -a $R/logs/box_run.log; }
status() { echo "$(date +%FT%T) $*" > $R/status.txt; log "STATUS $*"; }
nogo() { status "NOGO $*"; exit 2; }
# cell name -> model, mode, pp, tp.  q7_lw_pp4 = Qwen1.5-7B, lw, PP 4, TP 1;  q7_native_tp4 = PP 1, TP 4
parse() { local c=$1; MODEL_ID=$(case ${c%%_*} in q7) echo $Q7;; q14) echo $Q14;; q05) echo Qwen/Qwen1.5-0.5B-Chat;; esac)
  MODE=$(echo $c | cut -d_ -f2); local p=$(echo $c | cut -d_ -f3); PP=1; TP=1
  case $p in pp*) PP=${p#pp};; tp*) TP=${p#tp};; esac; export MODEL=$MODEL_ID; }
dl() {      # download (or resume) one model into the HF cache; marker when complete
  python -c "from huggingface_hub import snapshot_download as s; s('$1', allow_patterns=['*.json','*.safetensors','*.txt','tokenizer*','*.tiktoken'])" \
    >> $R/logs/dl_${1##*/}.log 2>&1 && touch $R/done/dl_${1##*/}; }
canary() { python run/canary_gemm.py --seconds 2 --label "$1" --out $R/logs/canary.csv >/dev/null 2>&1 || log "canary failed ($1)"; }

setup() {   # pristine copy for 'stock' -> patches 1,2,3,5,6 -> nsys -> model downloads (background)
  [ "${DRY:-0}" = 1 ] && { log "DRY: no installs (.venv is already patched)"; return 0; }
  python -c "import vllm,sys; sys.exit(vllm.__version__ != '0.34.0')" || nogo "vllm is not 0.34.0"
  local SP; SP=$(python -c "import vllm,os; print(os.path.dirname(os.path.dirname(vllm.__file__)))")
  if [ ! -d /opt/vllm-stock/vllm ]; then grep -q "local patch" $SP/vllm/v1/kv_offload/cpu/gpu_worker.py && nogo "site-packages already patched, no pristine copy"
    mkdir -p /opt/vllm-stock && cp -a $SP/vllm /opt/vllm-stock/ && log "pristine vllm copied to /opt/vllm-stock"; fi
  if [ ! -f $R/done/patched ]; then
    for p in 1_pin_offload_region 2_pr61054_device_pointers 3_writeback_schedule 5_layerwise_sync_load 6_lw_nowait_control; do
      patch -p1 -d $SP --forward --dry-run -s < vllm/patches/$p.patch >/dev/null || nogo "patch $p does not apply"
      patch -p1 -d $SP --forward -s --no-backup-if-mismatch < vllm/patches/$p.patch && log "patch $p applied"; done
    sha256sum vllm/patches/*.patch > $R/env/patches.sha256; touch $R/done/patched; fi
  export DEBIAN_FRONTEND=noninteractive
  command -v nsys >/dev/null || [ -x /usr/local/cuda/bin/nsys ] || { apt-get update -qq
    local pkg; pkg=$(apt-cache search --names-only '^nsight-systems-20[0-9.]+$' | awk '{print $1}' | sort -V | tail -1)
    [ -n "$pkg" ] && apt-get install -y -qq $pkg numactl >/dev/null && log "installed $pkg" || log "WARN: no nsys package; traces will be skipped"; }
  command -v numactl >/dev/null || apt-get install -y -qq numactl >/dev/null 2>&1 || true
  for m in $Q7 $Q14; do [ -f $R/done/dl_${m##*/} ] || dl $m & done
  log "model downloads started in the background"
}

accept() {  # record the machine, then gates: GPU count and model, x16 links, /dev/shm, host memory, idle GPUs
  nvidia-smi -q > $R/env/nvidia_smi_q.txt; nvidia-smi topo -m > $R/env/topo.txt 2>&1; lscpu > $R/env/lscpu.txt; free -g > $R/env/free.txt
  df -h /dev/shm > $R/env/shm.txt; numactl -H > $R/env/numa.txt 2>&1; lspci -vv 2>/dev/null | grep -E "VGA|3D|LnkCap:|LnkSta:" > $R/env/lspci_links.txt
  python -m pip freeze > $R/env/pip_freeze.txt 2>/dev/null; python -c "import vllm,torch; print('vllm',vllm.__version__,'torch',torch.__version__,'cuda',torch.version.cuda)" > $R/env/versions.txt
  nvidia-smi --query-gpu=index,name,pci.bus_id,pcie.link.gen.max,pcie.link.width.max,memory.total,memory.used,driver_version,pcie.link.width.current --format=csv > $R/env/gpus.csv
  cat $R/env/versions.txt $R/env/gpus.csv $R/env/topo.txt | tee -a $R/logs/box_run.log
  local n names widths shm avail; n=$(nvidia-smi -L | wc -l); names=$(tail -n +2 $R/env/gpus.csv | cut -d, -f2 | sort -u | wc -l)
  widths=$(tail -n +2 $R/env/gpus.csv | cut -d, -f9 | sort -u | tr -d ' ')   # negotiated width; .max is what the GPU supports, not the slot
  shm=$(df -BG --output=size /dev/shm | tail -1 | tr -dc 0-9); avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  [ "$n" -ge $NGPU_NEED ] && [ "$names" = 1 ] || nogo "need $NGPU_NEED identical GPUs, have $n ($names models)"
  [ "${DRY:-0}" = 1 ] || [ "$widths" = 16 ] || nogo "negotiated link width is '$widths', need 16"
  [ "$shm" -ge $(( OFFLOAD_GIB + 4 )) ] || nogo "/dev/shm ${shm}G < $(( OFFLOAD_GIB + 4 ))G for the CPU tier"
  [ "$avail" -ge $(( OFFLOAD_GIB + ${HOST_MARGIN_GIB:-16} )) ] || nogo "host memory ${avail}G too small"
  log "accept GO: $n GPUs, width $widths, /dev/shm ${shm}G, host available ${avail}G"
}

copy_engines() {      # copy engines per GPU + head-of-line test (optimizations/3_writeback/hol.py) on each GPU
  mkdir -p $R/copy_engines; python pp_multigpu/pp_tools.py engines --out $R/copy_engines/engines.csv | tee -a $R/logs/box_run.log
  for k in $(seq 0 $(( $(nvidia-smi -L | wc -l) - 1 ))); do CUDA_VISIBLE_DEVICES=$k python optimizations/3_writeback/hol.py > $R/copy_engines/hol_gpu$k.txt 2>&1; tail -4 $R/copy_engines/hol_gpu$k.txt; done
}

multi_gpu_copy() {      # concurrent pinned copies on GPU sets; link state read during a 4-GPU copy; host DRAM bandwidth
  mkdir -p $R/multi_gpu_copy; local f=$R/multi_gpu_copy/multi.csv; rm -f "$R/multi_gpu_copy/multi.csv"   # multi appends; start this phase from an empty file
  for s in $G1_SETS; do python pp_multigpu/pp_tools.py multi --gpus $s --dir H2D --label "h2d_$s" --out $f; done
  local all=${G1_SETS##* }
  for d in D2H both; do python pp_multigpu/pp_tools.py multi --gpus 0 --dir $d --label "${d}_0" --out $f; python pp_multigpu/pp_tools.py multi --gpus $all --dir $d --label "${d}_$all" --out $f; done
  python pp_multigpu/pp_tools.py multi --gpus $all --dir H2D --iters 400 --trials 1 --label linkcheck --out $R/multi_gpu_copy/linkcheck.csv & local p=$!
  sleep 4; nvidia-smi --query-gpu=index,pcie.link.gen.current,pcie.link.width.current,clocks.sm --format=csv > $R/multi_gpu_copy/link_under_load.csv; wait $p
  cat $R/multi_gpu_copy/link_under_load.csv | tee -a $R/logs/box_run.log
  if command -v g++ >/dev/null; then g++ -O3 -march=native -fopenmp measurements/hardware/host_bw.cpp -o $R/multi_gpu_copy/host_bw && OMP_PLACES=cores OMP_PROC_BIND=close $R/multi_gpu_copy/host_bw stream > $R/multi_gpu_copy/host_stream.csv
  else log "no g++: host DRAM bandwidth skipped"; fi
}

cell() {    # one server start: exactness, (calib), (KV-Bench), decode_load. $1 cell, $2 session (0 = smoke), $3 out dir
  local c=$1 s=$2 out=$3 t0=$SECONDS; parse $c; mkdir -p $out
  [ "${DRY:-0}" = 1 ] || [ -f $R/done/dl_${MODEL##*/} ] || { log "download of $MODEL not finished: resuming it in the foreground"; dl $MODEL || { log "download of $MODEL failed"; return 1; }; }
  canary "before_${c}_s$s"
  bash pp_multigpu/pp_server.sh start $MODEL $PP $TP $MODE ${c}_s$s > $out/server_start.txt 2>&1 || { cat $out/server_start.txt >> $R/logs/box_run.log; bash pp_multigpu/pp_server.sh stop; return 1; }
  local rc=0
  python pp_multigpu/pp_tools.py exact --out $out/exact.json > $out/exact.txt 2>&1 || rc=1
  if [ $MODE = lwctl ]; then :            # negative control: only the exactness file is needed
  elif [ $s = 0 ]; then   # smoke: one quick reload check; native cells also calibrate (T0 + C + (N-1)h) for the predictions
    python optimizations/7_layerwise_patch5/decode_load.py --mode $MODE --session 0 --rounds 1 --ds 0 --points 1024:64 --quick --out $out > $out/quick.txt 2>&1 || rc=1
    grep -q "reload ok 6/6" $out/quick.txt || rc=1
    if [ $MODE = native ] && [ $TP = 1 ]; then python pp_multigpu/pp_tools.py calib --mode $MODE --pp $PP --points $CALIB --out $out > $out/calib.txt 2>&1 || rc=1; fi
  else
    if [ $s = 1 ]; then python pp_multigpu/pp_tools.py kvbench --mode $MODE --out $out/kvbench --pool-tokens $POOL > $out/kvbench.txt 2>&1 || rc=1; fi
    python optimizations/7_layerwise_patch5/decode_load.py --mode $MODE --session $s --rounds $ROUNDS --ds $DS_A --points $POINTS_A --out $out/dl_a > $out/dl_a.txt 2>&1 || rc=1
    python optimizations/7_layerwise_patch5/decode_load.py --mode $MODE --session $s --rounds $ROUNDS --ds 0 --points $POINTS_B --out $out/dl_b > $out/dl_b.txt 2>&1 || rc=1
  fi
  curl -s localhost:8000/metrics > $out/metrics_end.txt; bash pp_multigpu/pp_server.sh stop; cp $SLOG/${c}_s$s.log $out/server.log 2>/dev/null; canary "after_${c}_s$s"
  echo "$c,$s,$(( SECONDS - t0 )),$rc" >> $R/logs/timing.csv; return $rc
}

smoke() {   # every cell + the negative controls once: starts? reload ok? exactness file written? pool fits?
  local bad="" c; for c in $CELLS $CONTROL; do [ -f $R/done/smoke_$c ] && continue; status "smoke $c"
    if cell $c 0 $R/smoke/$c; then touch $R/done/smoke_$c; grep -h "reload ok" $R/smoke/$c/quick.txt 2>/dev/null | tee -a $R/logs/box_run.log
    else bad="$bad $c"; log "smoke FAILED: $c"; fi; done
  python pp_multigpu/pp_tools.py compare $R/smoke/$REF/exact.json $R/smoke/*/exact.json --out $R/smoke/exact_compare.csv > /dev/null
  local blind; blind=$(python - "$R/smoke" $CONTROL <<'EOF'
import json, sys                     # a control is blind if its output equals lw at the same N: the missing wait changed nothing
root = sys.argv[1]
for c in sys.argv[2:]:
    ref, x = (json.load(open(f"{root}/{d}/exact.json")) for d in (c.replace("lwctl", "lw"), c))
    if all(ref[k]["tokens"] == x[k]["tokens"] and ref[k]["top5_first"] == x[k]["top5_first"] for k in ref): print(c)
EOF
)
  [ -z "$bad" ] || nogo "smoke failed for:$bad (logs in $R/logs)"
  [ -z "$blind" ] || nogo "negative control did not change the output: $blind (patch 5 hooks may not run)"
  local over; over=$(grep -ho "Overriding num_gpu_blocks=[0-9]*" $R/smoke/*/server.log | tr -dc '0-9\n' | sort -n | head -1)
  [ -n "$over" ] && [ "$over" -ge $BLOCKS ] || nogo "smallest free pool is ${over:-?} blocks < BLOCKS=$BLOCKS"
  log "smoke GO; smallest pool vLLM could fit: $over blocks (using $BLOCKS)"
}

predict() { # freeze predictions from the multi-GPU copy test + calibration before any matrix cell runs
  local m c; for m in $(for c in $CELLS; do echo ${c%%_*}; done | sort -u); do parse ${m}_native_pp1
    local cal; cal=$(ls $R/smoke/${m}_native_pp*/calib.csv 2>/dev/null); [ -n "$cal" ] || continue
    python pp_multigpu/pp_tools.py predict --model $MODEL --multi $R/multi_gpu_copy/multi.csv --calib $cal --out $R/predictions_$m.csv | tee -a $R/logs/box_run.log; done
}

matrix() {  # one session: every cell once, in a shuffled order (seed = session), retry a failed cell once
  local s=$1 c i=0 order; order=$(python -c "import random,sys; c=sys.argv[2:]; random.Random(int(sys.argv[1])).shuffle(c); print(' '.join(c))" $s $CELLS)
  local n; n=$(echo $order | wc -w)
  for c in $order; do i=$((i + 1)); [ -f $R/done/m${s}_$c ] && continue; status "matrix s$s $i/$n $c"
    cell $c $s $R/matrix/s$s/$c || { log "retry $c s$s"; cell $c $s $R/matrix/s$s/$c; } && touch $R/done/m${s}_$c || log "FAILED twice: $c s$s"
  done
  summary > /dev/null   # checkpoint: summary.csv + exact_compare_<model>.csv refreshed after every session
}

traces() {  # nsys timeline of a few reloads per cell: one clock for all GPUs (copy windows, overlap, stagger)
  local NSYS; NSYS=$(command -v nsys || echo /usr/local/cuda/bin/nsys); [ -x "$NSYS" ] || { log "no nsys: traces skipped"; return 0; }
  mkdir -p $R/traces; local c
  for c in $TRACE_CELLS; do [ -f $R/done/trace_$c ] && continue; parse $c; status "trace $c"
    PREFIX="$NSYS launch --session-new=pp --trace=cuda,nvtx --trace-fork-before-exec=true" bash pp_multigpu/pp_server.sh start $MODEL $PP $TP $MODE trace_$c > /dev/null || { bash pp_multigpu/pp_server.sh stop; continue; }
    python optimizations/7_layerwise_patch5/decode_load.py --mode $MODE --session 9 --rounds 1 --ds 0 --points $TRACE_POINT --quick --out $R/traces/warm_$c > /dev/null 2>&1
    $NSYS start --session=pp --output=$R/traces/$c --force-overwrite=true
    python optimizations/7_layerwise_patch5/decode_load.py --mode $MODE --session 9 --rounds 1 --ds 0 --points $TRACE_POINT --quick --out $R/traces/run_$c > /dev/null 2>&1
    $NSYS stop --session=pp; bash pp_multigpu/pp_server.sh stop
    $NSYS export --type sqlite --force-overwrite=true -o $R/traces/$c.sqlite $R/traces/$c.nsys-rep > /dev/null 2>&1 && \
      python pp_multigpu/pp_tools.py trace --sqlite $R/traces/$c.sqlite --out $R/traces/$c.csv > /dev/null; touch $R/done/trace_$c; done
}

summary() { # all CSVs -> summary.csv; exactness of every cell and session against the reference cell of its model
  python pp_multigpu/pp_tools.py summary --root $R
  local m; for m in $(for c in $CELLS; do echo ${c%%_*}; done | sort -u); do
    local ref=$R/matrix/s1/${m}_native_pp1/exact.json; [ -f $ref ] || ref=$R/matrix/s1/${m}_native_pp2/exact.json; [ -f $ref ] || ref=$R/matrix/s1/${m}_native_pp4/exact.json
    python pp_multigpu/pp_tools.py compare $ref $R/matrix/s*/${m}_*/exact.json --out $R/exact_compare_$m.csv > /dev/null; done
}

all() {
  local p; for p in setup accept copy_engines multi_gpu_copy smoke predict; do [ -f $R/done/$p ] && continue; status "phase $p"; $p && touch $R/done/$p || nogo "phase $p failed"; done
  nvidia-smi dmon -s pucvmet -o T -f $R/logs/dmon_$(date +%H%M%S).txt & local dmon=$!      # 1 s telemetry: power, clocks, PCIe rx/tx
  for s in $SESSIONS; do [ -f $R/done/matrix$s ] && continue; matrix $s; touch $R/done/matrix$s; done
  [ -f $R/done/traces ] || { traces; touch $R/done/traces; }
  kill $dmon 2>/dev/null; summary; status "DONE"
}
"$@"
