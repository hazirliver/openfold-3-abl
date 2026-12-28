#!/bin/bash
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --mem=256G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --job-name=of3-delivery
#SBATCH --output=delivery-%j.log
# One CUDA device for the real PyTorch listener. Both arms consume CPU tensors.
set -euo pipefail
umask 077
ulimit -n 65536
tools=$(realpath "$SLURM_SUBMIT_DIR")
[[ $tools == "$PWD" && $tools == "$STAGE"/profiling/delivery-???????? ]]
[[ $# == 1 && $1 =~ ^[a-f0-9]{64}$ && $SLURM_JOB_ID =~ ^[1-9][0-9]*$ ]]
[[ $SLURM_JOB_NUM_NODES:$SLURM_NTASKS:$SLURM_CPUS_PER_TASK == 1:8:4 ]]
[[ $PAIR_ROOT == "$STAGE"/profiling/repeat-???????? && $(realpath "$PAIR_ROOT") == "$PAIR_ROOT" ]]
[[ $RUNTIME == 8399 && $PARENT == parent-cueq-384-8051 && $AUDIT_384 == audit-8047 ]]
echo "$1  sha256sums" | sha256sum --quiet -c -
sha256sum --quiet -c sha256sums
result="$tools/delivery-$SLURM_JOB_ID.json"
[[ ! -e $result && ! -L $result ]]
phase=preflight
base=$(mktemp -d /tmp/ob0-delivery.XXXXXXXX)
exec 3>&1
# shellcheck disable=SC2329
cleanup() {
    if (( $? )); then
        echo "Delivery replay failed during $phase" >&3
        # Retain only error types and stack line numbers, without paths or payloads.
        grep -Eo '([[:alnum:]_]+Error|line [[:digit:]]+)' "$base/private.log" | tail -60 > "$tools/failure-$SLURM_JOB_ID.log" || :
    fi
    python3 -I -B -S -c 'import shutil,sys;shutil.rmtree(sys.argv[1])' "$base"
}
trap cleanup EXIT
exec > "$base/private.log" 2>&1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42
export OF3_TRAIN_SEED=42 OF3_AUDIT_RANKS=8 PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
export XDG_CACHE_HOME="$base/cache" TMPDIR="$base"
export PYTHONPATH="$PAIR_ROOT/candidate/src:$tools"
cd "$STAGE"
sha256sum --quiet -c pilot.verified
cd "$PAIR_ROOT"
echo 'b1727ae94ef7a5e4ccc8ebd1d083c71c426bbbf9051ccb1f1631b9c77d5b7a67  plan.json' | sha256sum --quiet -c -
for side in baseline candidate; do
    (cd "$side/src" && sha256sum --quiet -c ../preflight/core ../preflight/helpers)
done
cd "$base"
cp "$STAGE/env/runtime-$RUNTIME."{tar,sha256} .
sha256sum --quiet -c "runtime-$RUNTIME.sha256"
tar xf "runtime-$RUNTIME.tar"
export PATH="$base/venv/bin:$PATH"
audit="$PAIR_ROOT/candidate/src/scripts/openbind/check_audit.py"
python -B "$audit" "$STAGE/$AUDIT_384" --preflight "$STAGE/runs/$PARENT" --crop 384 --seed 42
python -B "$audit" "$STAGE/$AUDIT_384" --parent "$STAGE/runs/$PARENT"
mkdir scratch
python -B "$tools/delivery_parity.py" preflight "$base/scratch"
for phase in sync receive; do
    srun --mpi=none -N1 -n8 --ntasks-per-node=8 -c4 --gpu-bind=none --kill-on-bad-exit=1 \
        python -B "$tools/delivery_parity.py" "$phase" "$base/scratch"
    echo "Completed $phase replay" >&3
done
phase=compare
python -B "$tools/delivery_parity.py" compare "$base/scratch" > summary.json
test -s summary.json
cp summary.json "$result"
echo "Completed delivery comparison" >&3
