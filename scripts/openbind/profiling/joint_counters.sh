#!/bin/bash
# Replay both validated width-32 paths on the same captured tensors and gradients.
set -euo pipefail
umask 077
[[ $# == 1 && -s $1 && ! -e joint.ncu-rep ]]
cmd=(python -B -m scripts.openbind.profiling.tpf_joint "$1")
# Time the validated four-way reference outside profiler replay.
env -u OF3_JOINT_COUNTERS "${cmd[@]}" > check.log
metrics=(
    launch__registers_per_thread
    launch__shared_mem_per_block_dynamic
    dram__bytes.sum
    dram__throughput.avg.pct_of_peak_sustained_elapsed
    lts__t_bytes.sum
    sm__warps_active.avg.pct_of_peak_sustained_active
    sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed
    smsp__warps_eligible.avg.per_cycle_active
    smsp__issue_active.avg.pct_of_peak_sustained_active
    smsp__warp_issue_stalled_barrier_per_warp_active.pct
    smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct
    smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct
    smsp__inst_executed.sum
    smsp__sass_inst_executed_op_local_ld.sum
    smsp__sass_inst_executed_op_local_st.sum
    l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum
    l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum
    l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum
    l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum
)
requested=$(IFS=,; printf '%s' "${metrics[*]}")
printf '%s\n' "$requested" > requested.txt
ncu --version > ncu.version
# The first warmup quartet runs wheel before joint. Profile only those two
# calls. The independent event timings above are the sole timing source.
OF3_JOINT_COUNTERS=on timeout -k 10s 1040s ncu \
    --profile-from-start off --replay-mode kernel --clock-control none \
    --cache-control all --kernel-name regex:turbopairformer \
    --metrics "$requested" -o joint "${cmd[@]}" > joint.ncu.log 2>&1
ncu -i joint.ncu-rep --page raw --print-units base --csv > joint.csv
test -s joint.csv
