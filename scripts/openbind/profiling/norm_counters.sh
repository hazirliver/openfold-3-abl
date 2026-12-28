#!/bin/bash
# Run from a fresh results directory after hopper.sbatch verifies capture 8181.
set -euo pipefail
umask 077
[[ $# == 1 && -s $1 ]]
replay=(python -B -m scripts.openbind.profiling.norm_counters "$1")
metrics=dram__bytes.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_bytes.sum,sm__warps_active.avg.pct_of_peak_sustained_active
printf '%s\n' "$metrics" > requested.txt
ncu --version > ncu.version

# The only timings used for speed comparisons come from this clean run.
"${replay[@]}" > check.log
for arm in direct grad; do
    timeout -k 15s 180s nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none \
        -c cudaProfilerApi --capture-range-end=stop --export=sqlite -o "$arm" \
        "${replay[@]}" --profile "$arm" --tool nsys > "$arm.nsys.log" 2>&1
    # Preserve the sequence of reads and writes between launches. No kernel
    # name filter: the control includes two upcasts, all reductions and dx.
    timeout -k 15s 480s ncu --profile-from-start off --replay-mode application \
        --cache-control none --clock-control none --metrics "$metrics" -o "$arm" \
        "${replay[@]}" --profile "$arm" --tool ncu > "$arm.ncu.log" 2>&1
    ncu -i "$arm.ncu-rep" --page raw --print-units base --csv > "$arm.csv"
done
