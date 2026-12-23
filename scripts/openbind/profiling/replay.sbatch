#!/bin/bash
#SBATCH -p main
#SBATCH -N1
#SBATCH -n1
#SBATCH -c8
#SBATCH --mem=64G
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH -t 00:35:00
set -euo pipefail
umask 077
out="$C/counters-$SLURM_JOB_ID"
mkdir "$out"
base=$(mktemp -d)
trap 'python3 -c "import shutil,sys;shutil.rmtree(sys.argv[1])" "$base"' EXIT
cd "$base"
cp "$STAGE/env/runtime-$RUNTIME."{tar,sha256} .
sha256sum -c "runtime-$RUNTIME.sha256"
tar xf "runtime-$RUNTIME.tar"
export PATH="$base/venv/bin:/usr/local/cuda/bin:$PATH" TMPDIR="$base" XDG_CACHE_HOME="$base/cache"
export PYTHONPATH="$C/src" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TRITON_CACHE_DIR="$base/triton"
cd "$out"
nvidia-smi -q > gpu.txt
ncu --version
metrics=sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes.sum,lts__t_bytes.sum,sm__warps_active.avg.pct_of_peak_sustained_active,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__sass_inst_executed_op_local_ld.sum,smsp__sass_inst_executed_op_local_st.sum,launch__registers_per_thread
echo "$metrics" > requested.txt
ok=0
for kind in "${@:2}"; do
    input="$1/rank-0/$kind.pt"
    test -s "$input" || { echo "Missing $kind"; continue; }
    cmd=(python "${REPLAY_TOOLS:-$C/src/scripts/openbind/profiling}/isolate.py" "$input")
    "${cmd[@]}" > "$kind.check" 2>&1 || { tail -8 "$kind.check"; continue; }
    nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none -c cudaProfilerApi --capture-range-end=stop --export=sqlite -o "$kind" "${cmd[@]}" > "$kind.nsys.log" 2>&1 || continue
    ncu --profile-from-start off --replay-mode kernel --cache-control all --clock-control none --metrics "$metrics" -c 120 -o "$kind" "${cmd[@]}" > "$kind.ncu.log" 2>&1 || continue
    ncu -i "$kind.ncu-rep" --page raw --print-units base --csv > "$kind.csv"
    ncu -i "$kind.ncu-rep" --page source --print-source sass > "$kind.sass" 2>&1 || true
    ok=$((ok+1))
done
echo "$ok successful"
test "$ok" -eq "$(($#-1))"
