#!/usr/bin/env bash
# preflight.sh: one-minute check of the laptop before any measurement. Read-only.
# Run inside WSL2. Prints what the guide's section 1 assumes (GPU, VRAM, PCIe link, RAM, disk, CPU).
echo "== kernel / WSL";  uname -r; grep -qi microsoft /proc/version && echo "WSL2: yes" || echo "WSL2: no (native Linux)"
echo "== GPU";           nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,power.limit,temperature.gpu --format=csv
echo "== PCIe link (idle value is misleading: the link drops to Gen1 at idle)"
nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv
echo "   -> re-run while a GPU job is busy: python3 run/canary_gemm.py --seconds 10 & sleep 4; bash run/preflight.sh | tail -n 3"
echo "== CPU";           lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|L3|MHz"
echo "== RAM (WSL sees only its share; set it in %UserProfile%\\.wslconfig)"; free -h | head -n 2
echo "== disk (vLLM + torch + weights need about 20 GB)"; df -h . | tail -n 1
for d in ${CUDA_HOME:+"$CUDA_HOME/bin"} /usr/local/cuda/bin /usr/local/cuda-*/bin /opt/cuda/bin; do   # CUDA toolkit is often installed but not on PATH
  [ -x "$d/nvcc" ] && { export PATH="$d:$PATH"; echo "== CUDA toolkit found in $d"; break; }; done
echo "== toolchain";     if command -v nvcc >/dev/null; then nvcc --version | tail -n 1; else echo "nvcc: missing"; fi
python3 --version; (python3 -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'avail',torch.cuda.is_available())") 2>/dev/null || echo "torch: not installed yet"
if command -v nsys >/dev/null; then nsys --version; else echo "nsys: missing"; fi
if command -v ncu >/dev/null; then ncu --version | tail -n 1; else echo "ncu: missing"; fi
