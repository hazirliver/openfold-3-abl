#!/bin/bash
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --job-name=of3-suffix-eval
#SBATCH --output=/dev/null
set -euo pipefail
umask 077
ulimit -n 65536
exec >/dev/null 2>&1
work=$PWD
[[ $work == "$STAGE"/profiling/zip-eval-???????? && $SLURM_SUBMIT_DIR == "$work" ]]
[[ -O . && ! -e result.json && ! -e verified && ! -e manifest.json ]]
[[ $SLURM_JOB_ID =~ ^[1-9][0-9]*$ ]]
base=
phase=allocation
# shellcheck disable=SC2329
cleanup() {
    if (( $? )); then
        printf 'Suffix panel failed during %s\n' "$phase" > "$work/failure-$SLURM_JOB_ID.log"
    fi
    cd "$work"
    if [[ -n $base ]]; then
        python3 -I -B -S -c 'import shutil,sys; shutil.rmtree(sys.argv[1])' "$base"
    fi
}
trap cleanup EXIT
[[ $RUNTIME == 8399 && $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 1 ]]
# The archived evaluator independently checks torch.cuda.device_count() == 1.
[[ $SLURM_CPUS_PER_TASK == 8 && ${SLURM_GPUS_ON_NODE:-1} == 1 ]]
phase=manifest
[[ $# == 1 && $1 =~ ^[a-f0-9]{64}$ ]]
printf '%s  runner.sha256\n' "$1" | sha256sum --quiet -c -
sha256sum --quiet -c runner.sha256
read -r first second < config
if [[ $second == --reverse || $second == --scheduled || $second == --scheduled-reverse ]]; then
    [[ $first == repeat-wcau5nXw && $second == --reverse ||
       $first == repeat-2hEDSt6P && $second == --scheduled ||
       $first == repeat-2mTT7rwC && $second == --scheduled-reverse ]]
    flag=$second
    second=$STAGE/profiling/$first
    roots=("$second")
    prepare=("$second" "$flag")
else
    [[ $first =~ ^repeat-[a-zA-Z0-9]{8}$ && $second =~ ^repeat-[a-zA-Z0-9]{8}$ && $first != "$second" ]]
    [[ $first != repeat-wcau5nXw && $second != repeat-wcau5nXw ]]
    [[ $first != repeat-2hEDSt6P && $second != repeat-2hEDSt6P ]]
    [[ $first != repeat-2mTT7rwC && $second != repeat-2mTT7rwC ]]
    second=$STAGE/profiling/$second
    roots=("$STAGE/profiling/$first" "$second")
    prepare=("${roots[@]}")
fi
for root in "${roots[@]}"; do
    [[ -O $root && ! -L $root ]]
    cd "$root/baseline/src"
    sha256sum --quiet -c ../preflight/core
    sha256sum --quiet -c ../preflight/helpers
done
cd "$STAGE"
sha256sum --quiet -c pilot.verified
phase=runtime
base=$(mktemp -d /tmp/of3-suffix-eval.XXXXXXXX)
cd "$base"
cp "$STAGE/env/runtime-8399."{tar,sha256} .
sha256sum --quiet -c runtime-8399.sha256
tar xf runtime-8399.tar
export PATH="$base/venv/bin:$PATH" PYTHONPATH="$second/baseline/src"
export TMPDIR="$base" XDG_CACHE_HOME="$base/cache" PYTHONPYCACHEPREFIX="$base/pycache"
export TRITON_CACHE_DIR="$base/triton" TORCHINDUCTOR_CACHE_DIR="$base/inductor"
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=42 WANDB_MODE=disabled OF3_TRIANGLE_BACKEND=native
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cd "$work"
phase=training-receipts
python -B zip_suffix_quality.py prepare "${prepare[@]}" > "$base/queue"
[[ $(wc -l < "$base/queue") == "$((10 * ${#roots[@]}))" ]]
sha256sum manifest.json "$base/queue" runner.sha256 > "$base/checks"
while read -r round side seed; do
    [[ $round =~ ^[12]$ && $side =~ ^(baseline|candidate)$ && $seed =~ ^[0-4]$ ]]
    (( round <= ${#roots[@]} ))
    phase="panel-$round-$side-$seed"
    sha256sum --quiet -c "$base/checks"
    sha256sum --quiet -c runner.sha256
    srun -N1 -n1 --mpi=none python -B zip_suffix_quality.py score "$round" "$side" "$seed" </dev/null
done < "$base/queue"
phase=aggregation
sha256sum --quiet -c "$base/checks"
python -B zip_suffix_quality.py export > "$base/result.json"
python -B -c 'import json,sys
if json.load(open(sys.argv[1]))["quality_job"] != int(sys.argv[2]): sys.exit(1)' "$base/result.json" "$SLURM_JOB_ID"
printf '%s  runner.sha256\n' "$1" | sha256sum --quiet -c -
sha256sum --quiet -c runner.sha256
cp "$base/result.json" result.json
touch verified
