#!/bin/bash
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=6
#SBATCH --mem=128G
#SBATCH --time=00:42:00
#SBATCH --no-requeue
#SBATCH --job-name=of3-ordered-cpu
#SBATCH --output=cpu-%j.log
set -euo pipefail
umask 077
ulimit -n 65536
[[ $# == 2 && $1 =~ ^[a-f0-9]{64}$ && $2 =~ ^repeat-[a-zA-Z0-9]{8}$ ]]
tools=$SLURM_SUBMIT_DIR
cd "$tools"
[[ $(sha256sum inputs.sha256 | cut -d' ' -f1) == "$1" ]]
sha256sum --quiet -c inputs.sha256
base=$(mktemp -d /tmp/of3-ordered.XXXXXXXX)
cleanup() {
    if [[ $? -ne 0 && -s $base/private.log ]]; then
        tail -100 "$base/private.log" > "$tools/failure-$SLURM_JOB_ID.log"
    fi
    python3 -c 'import shutil,sys; shutil.rmtree(sys.argv[1])' "$base"
}
trap cleanup EXIT
exec > "$base/private.log" 2>&1
: "${STAGE:?}" "${PARENT:?}" "${AUDIT_384:?}"
[[ $PARENT == parent-cueq-384-8051 && ${AUDIT_384##*/} == audit-8047 ]]
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42
export PYTHONUNBUFFERED=1 WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=''
export OF3_TRAIN_SEED=42 OF3_AUDIT_RANKS=8
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
export XDG_CACHE_HOME="$base/cache" TMPDIR="$base"
cd "$STAGE"
sha256sum --quiet -c pilot.verified
pair="$STAGE/profiling/$2"
cd "$pair"
sha256sum --quiet -c - <<'PINS'
14a5afd4ed598c7b67eae10e482789b665d80fe5a5772b45db5e933474e86e5a  plan.json
e52c48b452e764fc5086e82869a2b28a97356e4977c5bf7642847d887efda5fe  candidate/preflight/core
ef60b6b2a3a52787d9dc35b4311507db48addabbfb975fa4634f586ac695a169  candidate/preflight/helpers
PINS
cd candidate/src
sha256sum --quiet -c ../preflight/core ../preflight/helpers
cd "$base"
cp "$STAGE/env/runtime-8399."{tar,sha256} .
sha256sum --quiet -c runtime-8399.sha256
tar xf runtime-8399.tar
export PATH="$base/venv/bin:$PATH" PYTHONPATH="$pair/candidate/src:$tools"
audit=$AUDIT_384
[[ $audit == /* ]] || audit=$STAGE/$audit
python -B "$pair/candidate/src/scripts/openbind/check_audit.py" "$audit" \
    --preflight "$STAGE/runs/$PARENT" --crop 384 --seed 42
srun --mpi=none -N1 -n2 --ntasks-per-node=2 -c6 --kill-on-bad-exit=1 \
    python -B "$tools/ordered_cpu.py" run "$base"
python -B "$tools/ordered_cpu.py" collect "$base" > result.json
cp result.json "$tools/result-$SLURM_JOB_ID.json"
