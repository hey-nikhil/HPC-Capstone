#!/usr/bin/env bash
# gpu_log.sh OUT.csv [interval_ms]: log clocks, power, temperature and throttle reasons while a run is going.
# Start it before a sweep point, stop it (kill %1 / Ctrl-C) after. Align rows to requests by timestamp.
# Usage:  bash run/gpu_log.sh results/telemetry/load_curve_rate2.csv 500 &
out=${1:?usage: gpu_log.sh OUT.csv [interval_ms]}; ms=${2:-500}; mkdir -p "$(dirname "$out")"
base=timestamp,clocks.sm,clocks.max.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used,pcie.link.gen.current,pcie.link.width.current
# the throttle field was renamed in newer drivers; try the new name first
for f in clocks_event_reasons.active clocks_throttle_reasons.active; do
  if nvidia-smi --query-gpu=$base,$f --format=csv,noheader -i 0 >/dev/null 2>&1; then
    exec nvidia-smi --query-gpu=$base,$f --format=csv,nounits -lms "$ms" -i 0 > "$out"
  fi
done
exec nvidia-smi --query-gpu=$base --format=csv,nounits -lms "$ms" -i 0 > "$out"
