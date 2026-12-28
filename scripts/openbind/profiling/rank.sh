#!/bin/bash
set -euo pipefail
export OUT="$ATTEMPT/rank-$SLURM_PROCID"
mkdir "$OUT"
if [[ "$SLURM_PROCID" == 0 && -z ${OF3_REPLAY:-} && ${RUN_KEY:-} != candidate-phases ]]; then
  nvidia-smi --query-gpu=timestamp,index,clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit,memory.used,utilization.gpu --format=csv -l 2 > "$OUT/telemetry.csv" &
  monitor=$!
  trap 'kill "$monitor" 2>/dev/null || true' EXIT
fi
if [[ -n ${OF3_REPLAY:-} ]]; then
    export DETAIL_RANK=$((SLURM_PROCID-SLURM_LOCALID))
fi
cmd=(python "$ATTEMPT/tools/trace_rank.py" "$1")
if [[ ${RUN_KEY:-} == candidate-phases && -f "$ATTEMPT/tools/kernel_window.py" && $SLURM_PROCID == 0 ]]; then
    [[ $MODE == markers && $DETAIL_RANK == 0 ]]
    [[ $FIRST:$LAST:$STOP == 232:238:244 && $OF3_NODES:$OF3_PER_NODE == 1:8 ]]
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
      -c cudaProfilerApi --capture-range-end=stop --export=sqlite -o "$OUT/window" "${cmd[@]}"
elif [[ "$SLURM_PROCID" == "${DETAIL_RANK:-0}" && $MODE == nsys ]]; then
    nsys profile -t cuda,nvtx,osrt --sample=none --cpuctxsw=none \
      -c cudaProfilerApi --capture-range-end=stop --export=sqlite -o "$OUT/window" "${cmd[@]}"
else
    "${cmd[@]}"
fi
