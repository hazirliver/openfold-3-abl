#!/bin/bash
set -euo pipefail
export OUT="$ATTEMPT/rank-$SLURM_PROCID"
mkdir "$OUT"
if [[ "$SLURM_PROCID" == 0 ]]; then
  nvidia-smi --query-gpu=timestamp,index,clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit,memory.used,utilization.gpu --format=csv -l 2 > "$OUT/telemetry.csv" &
  monitor=$!
  trap 'kill "$monitor" 2>/dev/null || true' EXIT
fi
cmd=(python "$ATTEMPT/tools/trace_rank.py" "$1")
if [[ "$SLURM_PROCID" == "${DETAIL_RANK:-0}" && $MODE == nsys ]]; then
    nsys profile -t cuda,nvtx,osrt --sample=none --cpuctxsw=none \
      -c cudaProfilerApi --capture-range-end=stop --export=sqlite -o "$OUT/window" "${cmd[@]}"
else
    "${cmd[@]}"
fi
