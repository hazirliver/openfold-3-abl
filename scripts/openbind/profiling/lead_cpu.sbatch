#!/bin/bash
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=4
#SBATCH --mem=512G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --job-name=of3-lead-cpu
#SBATCH --output=lead-cpu-%j.log
set -euo pipefail
umask 077
ulimit -n 65536
tools=$(realpath "${SLURM_SUBMIT_DIR:?}")
pair=$(realpath "${PAIR_ROOT:?}")
[[ $# == 0 && $pair == "$tools/snapshot" && $STAGE == /* ]]
[[ $RUNTIME == 8399 && $PARENT == parent-native-384-8433 && $AUDIT_384 == audit-8431 ]]
[[ $SLURM_JOB_NUM_NODES:$SLURM_NTASKS:$SLURM_CPUS_PER_TASK == 1:16:4 ]]
[[ -z ${SLURM_JOB_GPUS:-} && $SLURM_JOB_ID =~ ^[1-9][0-9]*$ ]]
(cd "$tools" && sha256sum --quiet -c sha256sums)
result="$tools/lead-$SLURM_JOB_ID.json"
[[ ! -e $result && ! -L $result ]]
base=$(mktemp -d /tmp/ob0-lead.XXXXXXXX)
phase=preflight
# shellcheck disable=SC2329
cleanup() {
    if [[ $? -ne 0 ]]; then
        echo "CPU replay failed in $phase" >&3
    fi
    python3 -c 'import shutil,sys;shutil.rmtree(sys.argv[1])' "$base"
}
exec 3>&1
trap cleanup EXIT
exec > "$base/private.log" 2>&1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42
export PYTHONUNBUFFERED=1 WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=''
export OF3_TRAIN_SEED=42 OF3_AUDIT_RANKS=16 PAIR_ROOT="$pair"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
export XDG_CACHE_HOME="$base/cache" TMPDIR="$base"
cd "$STAGE"
sha256sum --quiet -c pilot.verified
cmp "env/runtime-$RUNTIME.sha256" "runs/$PARENT/runtime-$RUNTIME.sha256"
for side in baseline candidate; do
    (cd "$pair/$side/src" && sha256sum --quiet -c ../preflight/core ../preflight/helpers)
done
cd "$base"
cp "$STAGE/env/runtime-$RUNTIME."{tar,sha256} .
sha256sum --quiet -c "runtime-$RUNTIME.sha256"
tar xf "runtime-$RUNTIME.tar"
export PATH="$base/venv/bin:$PATH"
audit="$pair/baseline/src/scripts/openbind/check_audit.py"
python "$audit" "$STAGE/$AUDIT_384" --preflight "$STAGE/runs/$PARENT" --crop 384 --seed 42
python "$audit" "$STAGE/$AUDIT_384" --parent "$STAGE/runs/$PARENT"
export PYTHONPATH="$pair/candidate/src:$tools"
mkdir "$base/receipts"
options=()
if [[ -f $tools/zip_overlap_worker.py ]]; then
    mkdir "$base/receipts/overlap"
    options+=(--overlap)
fi
for side in baseline candidate; do
    phase=$side
    srun --mpi=none -N1 -n16 --ntasks-per-node=16 -c4 --kill-on-bad-exit=1 \
        env CUDA_VISIBLE_DEVICES="" python -B "$tools/lead_cpu.py" "$side" "$base/receipts" "${options[@]}"
    echo "Completed $side CPU replay" >&3
done
phase=comparison
python -BS "$tools/lead_cpu.py" compare "$base/receipts" "${options[@]}" > "$base/summary.json"
test -s "$base/summary.json"
cp "$base/summary.json" "$result"
echo "Completed paced 16-rank CPU comparison" >&3
