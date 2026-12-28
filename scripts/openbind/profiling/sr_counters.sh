#!/bin/bash
# Capture only the four SR leaves of each replay. No timing runs.
set -euo pipefail
umask 077
[[ $# == 1 && -s $1 ]]
replay=(python -B -m scripts.openbind.profiling.tpf_tune_banks "$1")
metrics=(
    l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum
    l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum
    l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum
    l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum
    smsp__sass_inst_executed_op_local_ld.sum
    smsp__sass_inst_executed_op_local_st.sum
    dram__bytes.sum
    launch__registers_per_thread
    sm__warps_active.avg.pct_of_peak_sustained_active
    sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed
    dram__throughput.avg.pct_of_peak_sustained_elapsed
    launch__shared_mem_per_block_dynamic
)
requested=$(IFS=,; printf '%s' "${metrics[*]}")
printf '%s\n' "$requested" > requested.txt

# 15 + 2 * (550 + 25) = 1,165 seconds including kill grace periods.
timeout -k 5s 10s ncu --version > ncu.version
for arm in stock banks; do
    timeout -k 5s 545s ncu --profile-from-start off --replay-mode kernel \
        --clock-control none --cache-control all \
        --kernel-name regex:turbopairformer_sr_leaf_kernel \
        --metrics "$requested" -o "$arm" \
        "${replay[@]}" --profile "$arm" > "$arm.ncu.log" 2>&1
    timeout -k 5s 20s ncu -i "$arm.ncu-rep" --page raw --print-units base --csv > "$arm.csv"
done
