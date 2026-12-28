#!/bin/bash
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=4
#SBATCH --mem=256G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --job-name=of3-prefetch-cpu
#SBATCH --output=prefetch-parity-%j.log
# Submit from a private directory containing this script, prefetch_parity.py and
# audit_loader.py. Export the existing pilot variables and PAIR_ROOT first.
set -euo pipefail
umask 077
ulimit -n 65536
: "${STAGE:?}" "${RUNTIME:?}" "${PARENT:?}" "${AUDIT_384:?}" "${PAIR_ROOT:?}"
tools=$(realpath "${PARITY_DIR:-$SLURM_SUBMIT_DIR}")
pair=$(realpath "$PAIR_ROOT")
mode=${1:-parity}
[[ $mode == parity || $mode == worker-cost || $mode == archive-cost || $mode == zip-prefix || $mode == zip-full || $mode == zip-wide-prefix || $mode == zip-wide-full || $mode == zip-wide-12-full ]]
[[ $STAGE == /* && $RUNTIME =~ ^[0-9]+$ && $SLURM_NTASKS == 8 ]]
[[ $tools != "$pair" && $tools != "$pair/"* ]]
[[ -s $tools/prefetch_parity.py && -s $tools/audit_loader.py ]]
result="$tools/parity-$SLURM_JOB_ID.json"
if [[ $mode == *-cost ]]; then result="$tools/cost-$SLURM_JOB_ID.json"; fi
[[ ! -e $result ]]
base=$(mktemp -d /tmp/ob0-parity.XXXXXXXX)
phase=preflight
# shellcheck disable=SC2329
cleanup() {
    if [[ $? -ne 0 ]]; then
        echo "CPU parity failed in $phase" >&3
        # Keep diagnostics with this private attempt only, outside published JSON.
        tail -150 "$base/private.log" > "$tools/failure-$SLURM_JOB_ID.log"
    fi
    python3 -c 'import shutil,sys;shutil.rmtree(sys.argv[1])' "$base"
}
exec 3>&1
trap cleanup EXIT
# Keep exception details, source paths and sample identifiers in scratch.
exec > "$base/private.log" 2>&1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42
export PYTHONUNBUFFERED=1 WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=''
export OF3_TRAIN_SEED=42 OF3_AUDIT_RANKS=8 PAIR_ROOT="$pair"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
export XDG_CACHE_HOME="$base/cache" TMPDIR="$base"
audit=$AUDIT_384
[[ $audit == /* ]] || audit=$STAGE/$audit
cd "$STAGE"
sha256sum --quiet -c pilot.verified
for side in baseline candidate; do
    (cd "$pair/$side/src" && sha256sum --quiet -c ../preflight/core ../preflight/helpers)
done
cd "$base"
cp "$STAGE/env/runtime-$RUNTIME."{tar,sha256} .
sha256sum --quiet -c "runtime-$RUNTIME.sha256"
tar xf "runtime-$RUNTIME.tar"
export PATH="$base/venv/bin:$PATH"
python "$pair/baseline/src/scripts/openbind/check_audit.py" "$audit" \
    --preflight "$STAGE/runs/$PARENT" --crop 384 --seed 42
if [[ $mode == *-cost ]]; then
    if [[ $mode == archive-cost ]]; then
        phase=archive-reference
        export PYTHONPATH="$pair/baseline/src:$tools"
        srun --mpi=none -N1 -n8 --ntasks-per-node=8 -c4 --kill-on-bad-exit=1 \
            python "$tools/prefetch_parity.py" archive-reference "$base"
    fi
    phase=$mode
    export PYTHONPATH="$pair/candidate/src:$tools"
    mkdir "$base/cost"
    srun --mpi=none -N1 -n8 --ntasks-per-node=8 -c4 --kill-on-bad-exit=1 \
        python "$tools/prefetch_parity.py" "$mode" "$base"
    phase="${mode%-cost}-summary"
    python "$tools/prefetch_parity.py" "$phase" "$base" > "$base/cost.json"
    test -s "$base/cost.json"
    cp "$base/cost.json" "$result"
    echo "Completed $mode profile" >&3
    exit 0
fi
if [[ $mode == zip-* ]]; then mkdir "$base/stream"; fi
for side in baseline candidate; do
    phase=$side
    replay=("$side" "$base")
    if [[ $mode == zip-* ]]; then
        export PYTHONPATH="$pair/candidate/src:$tools"
        replay=("$mode" "$base" "$side")
    else
        export PYTHONPATH="$pair/$side/src:$tools"
    fi
    srun --mpi=none -N1 -n8 --ntasks-per-node=8 -c4 --kill-on-bad-exit=1 \
        python "$tools/prefetch_parity.py" "${replay[@]}"
    echo "Completed $side CPU replay" >&3
done
phase=comparison
status=0
review=(compare "$base")
if [[ $mode == zip-* ]]; then review=("$mode" "$base" compare); fi
python "$tools/prefetch_parity.py" "${review[@]}" > "$base/summary.json" || status=$?
test -s "$base/summary.json"
cp "$base/summary.json" "$result"
cat "$result" >&3
exit "$status"
