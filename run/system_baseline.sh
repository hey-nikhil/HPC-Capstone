#!/usr/bin/env bash
# system_baseline.sh [OUT.txt]: read-only full system snapshot to capture before each experiment.
# Covers WSL side (GPU, clocks, throttle, RAM, torch/CUDA) and, via interop, the Windows side
# (power plan, AC power, Armoury Crate services, WSL config, GPU processes). Changes nothing.
# Complements preflight.sh (quick check) and gpu_log.sh (telemetry during a run).
# Usage:  bash run/system_baseline.sh            # prints and saves run/baselines/baseline_<ts>.txt
#         bash run/system_baseline.sh --no-bench  # skip the 10 s bandwidth/matmul check
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bench=1; out=""
for a in "$@"; do case "$a" in --no-bench) bench=0;; *) out="$a";; esac; done
ts=$(date +%Y%m%dT%H%M%S); mkdir -p "$here/baselines"; out=${out:-$here/baselines/baseline_$ts.txt}
PY="$here/../../.venv/bin/python"; [ -x "$PY" ] || PY=python3

{
echo "# system baseline $ts  host=$(hostname)"
echo "== WSL kernel / memory / CPU"
uname -r; grep MemTotal /proc/meminfo; grep SwapTotal /proc/meminfo; nproc
lscpu | grep -E "Model name|L3"; grep -m1 MHz /proc/cpuinfo
echo "cpu governor/boost not exposed in WSL2; check Windows plan below"
echo "== disk"; df -h . | tail -n 1
echo "== GPU (WSL view)"
nvidia-smi --query-gpu=name,driver_version,pstate,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,power.draw,power.limit,power.default_limit,power.max_limit,temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv
nvidia-smi -q -d PERFORMANCE | grep -E "Performance State|Idle|SW Power Cap|HW Slowdown|HW Thermal|HW Power Brake|SW Thermal|Reliability|Board Limit" | sed 's/^ *//'
echo "== compute procs on GPU (a running job here skews every measurement)"
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
pgrep -af "python.*(canary|bench|vllm)" || echo "no bench/vllm python running"
echo "== toolchain"
(nvcc --version | tail -n 1) 2>/dev/null || echo "nvcc: missing (fine for torch wheels; needed only to compile CUDA)"
"$PY" -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'avail',torch.cuda.is_available(),'cudnn',torch.backends.cudnn.version());p=torch.cuda.get_device_properties(0);print(p.name,'SMs',p.multi_processor_count,'cc',f'{p.major}.{p.minor}','VRAM_GB',round(p.total_memory/2**30,2))" 2>&1
(nsys --version) 2>/dev/null || echo "nsys: missing"; (ncu --version | tail -n 1) 2>/dev/null || echo "ncu: missing"
echo; echo "######## WINDOWS SIDE ########"
if ! powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(wslpath -w "$here/system_baseline_win.ps1")" 2>/dev/null | tr -d '\r' | grep -q .; then
  echo "WSL->Windows interop is not working here (binfmt WSLInterop missing, 'Exec format error')."
  echo "Run this in a Windows PowerShell instead and keep its output with this file:"
  echo "  powershell -NoProfile -File \"$(wslpath -w "$here/system_baseline_win.ps1")\" > baseline_win.txt"
  echo "Or fix interop from Windows with: wsl --shutdown   (then reopen WSL; kills running jobs)"
else
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(wslpath -w "$here/system_baseline_win.ps1")" 2>/dev/null | tr -d '\r'
fi
if [ "$bench" = 1 ]; then
  echo; echo "== quick bandwidth / matmul check"
  "$PY" "$here/mem_bw_check.py"
fi
} 2>&1 | grep -v "screen size is bogus" | tee "$out"
echo "saved: $out"
