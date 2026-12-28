#!/bin/bash
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
# Run from a fresh, private baseline snapshot with profiling files staged.
set -euo pipefail
umask 077
src="$PWD"
base=$(mktemp -d /tmp/of3-hopper.XXXXXXXX)
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$base"' EXIT
out="$src/results-$SLURM_JOB_ID"
mkdir "$out"
sha256sum --quiet -c hopper.sha256
cd "$base"
cp "$STAGE/env/runtime-$RUNTIME."{tar,sha256} .
sha256sum -c "runtime-$RUNTIME.sha256"
tar xf "runtime-$RUNTIME.tar"
export PATH="$base/venv/bin:/usr/local/cuda/bin:$PATH" PYTHONPATH="$src"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2
export TMPDIR="$base" TRITON_CACHE_DIR="$base/triton" XDG_CACHE_HOME="$base/cache"
cd "$out"
nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv
case "$1" in
    tpf-joint-build)
        [[ ${2:?} == 768 ]]
        OF3_TPF_JOINT=$(mktemp -d "$base/joint.XXXXXXXX")
        export OF3_TPF_JOINT
        python -B -m scripts.openbind.profiling.tpf_joint_build | tee check.log
        python -B -c 'import torch
from scripts.openbind.profiling import tpf_joint_build
forward, backward = tpf_joint_build.load(require_pinned=False)'
        ;;
    shape-power)
        [[ ${2:?} == full ]]
        python -m scripts.openbind.profiling.check_shape_power --hopper | tee check.log
        ;;
    shape-sustain)
        [[ ${2:?} == full ]]
        python -m scripts.openbind.profiling.check_shape_sustain --hopper | tee check.log
        ;;
    pair-dispatch)
        OF3_PAIR_NORM_H100=1 python -m unittest \
            scripts.openbind.profiling.test_pair_norm_dispatch.PairNormDispatch.test_h100_autocast_and_checkpoint | tee check.log
        ;;
    pair-norm|pair-bf16|pair-grad|norm-counters)
        case_dir="${2:?verified capture directory}"
        input="$case_dir/rank-0/norm.pt"
        [[ -f "$case_dir/partial-verified" && -s "$input" ]]
        sha256sum "$input" | cut -d' ' -f1 > input.sha256
        case $(cat "$case_dir/id") in
            8180) expected=624003ba1040dd25272403e0af5c96c6ac2e601964ab138e2229858195b07afa ;;
            8192) expected=6abeebf5d71dcb04cb4f84498f30e2a99230fc61343bbdf11e39ea95efc687ca ;;
            8181) expected=3b844e68cd8d673d6f5f5b1a9722adb5eda9bac1322a087274d748d9ac28fecc ;;
            *) exit 2 ;;
        esac
        [[ $(cat input.sha256) == "$expected" ]]
        if [[ $1 == norm-counters ]]; then
            [[ $(cat "$case_dir/id") == 8181 ]]
            bash "$src/scripts/openbind/profiling/norm_counters.sh" "$input"
        elif [[ $1 == pair-grad ]]; then
            python -m scripts.openbind.profiling.check_pair_grad "$input" | tee check.log
        else
            opts=()
            if [[ $1 == pair-bf16 ]]; then opts+=(--bf16); fi
            python -m scripts.openbind.profiling.check_pair_norm "$input" "${opts[@]}" | tee check.log
        fi
        ;;
    group-index)
        python -m scripts.openbind.profiling.check_group_index --hopper --tokens "${2:?}" | tee check.log
        ;;
    pair-groups)
        python -m scripts.openbind.profiling.check_pair_groups --hopper --tokens "${2:?}" | tee check.log
        ;;
    transition-tiles|transition-sweep)
        [[ ${2:?} == 768 ]]
        opts=()
        if [[ $1 == transition-sweep ]]; then opts+=(--sweep); fi
        python -m scripts.openbind.profiling.check_transition_tiles --hopper --tokens "$2" "${opts[@]}" | tee check.log
        ;;
    bmm-pack)
        [[ ${2:?} == 768 ]]
        python -m scripts.openbind.profiling.check_bmm_pack "$2" | tee check.log
        ;;
    head-projection)
        [[ ${2:?} == 768 ]]
        python -B -m scripts.openbind.profiling.check_head_projection --hopper --tokens "$2" | tee check.log
        ;;
    projection-gate)
        [[ ${2:?} == 768 ]]
        python -B -m scripts.openbind.profiling.check_projection_gate --hopper --tokens "$2" | tee check.log
        ;;
    gate-bf16)
        [[ ${2:?} == 768 ]]
        python -m scripts.openbind.profiling.check_gate_bf16 | tee check.log
        ;;
    residual-bf16)
        [[ ${2:?} == 768 ]]
        python -m scripts.openbind.profiling.check_residual_bf16 --hopper --tokens "$2" | tee check.log
        ;;
    residual-counters)
        [[ ${2:?} == 768 ]]
        bash "$src/scripts/openbind/profiling/residual_counters.sh"
        ;;
    bias-layout)
        [[ ${2:?} =~ ^(384|640|768)$ ]]
        python -m scripts.openbind.profiling.check_bias_layout --hopper --tokens "$2" | tee check.log
        ;;
    bias-out)
        [[ ${2:?} == 768 ]]
        python -m scripts.openbind.profiling.check_bias_out --hopper --tokens "$2" | tee check.log
        ;;
    bias-adds)
        [[ ${2:?} == 768 ]]
        python -m scripts.openbind.profiling.check_bias_adds --hopper --tokens "$2" | tee check.log
        ;;
    bias-sdpa)
        [[ ${2:?} == 768 ]]
        python -m scripts.openbind.profiling.check_bias_sdpa --hopper --tokens "$2" | tee check.log
        ;;
    pair-swiglu)
        python -m scripts.openbind.profiling.check_pair_swiglu --hopper --tokens "${2:?}" | tee check.log
        ;;
    loss-reuse)
        python -m scripts.openbind.profiling.check_loss_reuse --hopper --atoms "${2:?}" | tee check.log
        ;;
    compile-restart)
        [[ ${2:?} == 4401 ]]
        export TORCHINDUCTOR_COMPILE_THREADS=2 PYTHONHASHSEED=42
        python -B -m scripts.openbind.profiling.check_compile_restart --hopper --atoms "$2" | tee check.log
        ;;
    loss-compile)
        export TORCHINDUCTOR_CACHE_DIR="$base/inductor" TORCHINDUCTOR_COMPILE_THREADS=2
        python -m scripts.openbind.profiling.check_loss_compile --hopper --atoms "${2:?}" | tee check.log
        ;;
    hybrid-attn)
        python -m scripts.openbind.profiling.check_hybrid_attn --hopper --tokens "${2:?}" | tee check.log
        ;;
    denoise-graph)
        python -m scripts.openbind.profiling.check_denoise_graph --hopper --tokens "${2:?}" --blocks 24 | tee check.log
        ;;
    denoise-amp)
        python -m scripts.openbind.profiling.check_denoise_graph --hopper --training-amp --tokens "${2:?}" --blocks 24 | tee check.log
        ;;
    ema-foreach)
        python -m scripts.openbind.profiling.check_ema --hopper --pairs 6 | tee check.log
        ;;
    grad-runs)
        python -m scripts.openbind.profiling.check_grad_runs --hopper | tee check.log
        ;;
    grad-foreach)
        python -m scripts.openbind.profiling.check_grad_foreach --hopper | tee check.log
        ;;
    rollout-replay)
        python -m scripts.openbind.profiling.check_rollout_replay --hopper --tokens "${2:?}" --blocks 24 | tee check.log
        ;;
    rollout-amp)
        python -m scripts.openbind.profiling.check_rollout_replay --hopper --training-amp --tokens "${2:?}" --blocks 24 | tee check.log
        ;;
    rollout-graph)
        python -m scripts.openbind.profiling.check_rollout_graph --hopper --tokens "${2:?}" --blocks 24 | tee check.log
        ;;
    rollout-bias)
        python -m scripts.openbind.profiling.check_rollout_bias --hopper --tokens "${2:?}" --blocks 24 | tee check.log
        ;;
    packed-qkv)
        python -m scripts.openbind.profiling.check_packed_qkv --hopper --tokens "${2:?}" | tee check.log
        ;;
    attention|shadow-delta|sr-bound|sr-banks|sr-counters|sr-stats|tpf-replay-cache|tpf-pv|tpf-dkv|tpf-joint)
        case_dir="${2:?verified capture directory}"
        [[ -f "$case_dir/partial-verified" && -s "$case_dir/rank-0/attention.pt" ]]
        input="$case_dir/rank-0/attention.pt"
        sha256sum "$input" | cut -d' ' -f1 > input.sha256
        if [[ $1 == sr-banks || $1 == sr-counters || $1 == sr-stats || $1 == tpf-replay-cache || $1 == tpf-pv || $1 == tpf-dkv || $1 == tpf-joint ]]; then
            [[ $(cat "$case_dir/id") == 8138 ]]
            grep -Fxq db4f4dd51ee6a700971a9a02d51a229f767140e712bd7c93ff676feb486312b6 input.sha256
            if [[ $1 == tpf-pv ]]; then
                python -m scripts.openbind.profiling.tpf_pv "$input" | tee check.log
            elif [[ $1 == tpf-joint ]]; then
                python -m scripts.openbind.profiling.tpf_joint "$input" | tee check.log
            elif [[ $1 == tpf-dkv ]]; then
                python -m scripts.openbind.profiling.tpf_dkv "$input" | tee check.log
            elif [[ $1 == tpf-replay-cache ]]; then
                python -m scripts.openbind.profiling.tpf_replay_cache "$input" | tee check.log
            elif [[ $1 == sr-stats ]]; then
                python -m scripts.openbind.profiling.tpf_tune_stats "$input" | tee check.log
            elif [[ $1 == sr-banks ]]; then
                python -m scripts.openbind.profiling.tpf_tune_banks "$input" | tee check.log
            else
                bash "$src/scripts/openbind/profiling/sr_counters.sh" "$input"
            fi
            touch verified
            exit 0
        fi
        if [[ $1 == sr-bound ]]; then
            python -m scripts.openbind.profiling.tpf_tune_sr "$input" | tee check.log
            touch verified
            exit 0
        fi
        if [[ $1 == shadow-delta ]]; then
            python -m scripts.openbind.profiling.tpf_tune_delta "$input" | tee check.log
            touch verified
            exit 0
        fi
        metrics=sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes.sum,lts__t_bytes.sum,sm__warps_active.avg.pct_of_peak_sustained_active,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__sass_inst_executed_op_local_ld.sum,smsp__sass_inst_executed_op_local_st.sum,launch__registers_per_thread
        echo "$metrics" > requested.txt
        replay=(python -m scripts.openbind.profiling.hopper_attention "$input")
        "${replay[@]}" | tee check.log
        for arm in cueq turbo; do
            nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none -c cudaProfilerApi --capture-range-end=stop --export=sqlite -o "$arm" "${replay[@]}" --profile "$arm" > "$arm.nsys.log" 2>&1
            ncu --profile-from-start off --replay-mode kernel --cache-control all --clock-control none --metrics "$metrics" -o "$arm" "${replay[@]}" --profile "$arm" > "$arm.ncu.log" 2>&1
            ncu -i "$arm.ncu-rep" --page raw --print-units base --csv > "$arm.csv"
            ncu -i "$arm.ncu-rep" --page source --print-source sass > "$arm.sass"
        done
        ;;
    *) echo 'Unrecognized experiment' >&2; exit 2 ;;
esac
touch verified
