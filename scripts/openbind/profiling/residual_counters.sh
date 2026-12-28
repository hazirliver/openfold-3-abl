#!/bin/bash
# Run from a fresh results directory with the pinned snapshot on PYTHONPATH.
set -euo pipefail
umask 077
[[ $# == 0 ]]
replay=(python -B -m scripts.openbind.profiling.residual_counters)
metrics=dram__bytes.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_bytes.sum,sm__warps_active.avg.pct_of_peak_sustained_active
printf '%s\n' "$metrics" > requested.txt
timeout -k 5s 10s ncu --version > ncu.version

# Bound all commands, including exports and kill grace periods, to 1,515 s.
timeout -k 5s 75s "${replay[@]}" > check.log
for arm in dense-native dense-fused transposed-native transposed-fused; do
    timeout -k 5s 100s nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none \
        -c cudaProfilerApi --capture-range-end=stop --export=sqlite -o "$arm" \
        "${replay[@]}" --profile "$arm" --tool nsys > "$arm.nsys.log" 2>&1
    # Preserve intermediate traffic between the native multiply and add.
    timeout -k 5s 220s ncu --profile-from-start off --replay-mode application \
        --cache-control none --clock-control none --metrics "$metrics" -o "$arm" \
        "${replay[@]}" --profile "$arm" --tool ncu > "$arm.ncu.log" 2>&1
    timeout -k 5s 20s ncu -i "$arm.ncu-rep" --page raw --print-units base --csv > "$arm.csv"
done
