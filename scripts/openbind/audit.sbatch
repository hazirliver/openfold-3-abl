#!/bin/bash
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=4
#SBATCH --mem=256G
#SBATCH --time=01:15:00
#SBATCH --no-requeue

# Preview exactly the PDB-only training sampler on CPU workers.
set -euo pipefail
umask 077
ulimit -n 65536
: "${STAGE:?absolute stage}" "${RUNTIME:?runtime build number}"
crop=${1:-384}
[[ $crop =~ ^(384|640|768)$ ]]
[[ $RUNTIME =~ ^[0-9]+$ ]]
cd "$STAGE"
sha256sum -c pilot.verified
base=$(mktemp -d /tmp/ob0-audit.XXXXXXXX)
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$base"' EXIT
cp "env/runtime-$RUNTIME."{tar,sha256} "$base/"
cd "$base"
sha256sum -c "runtime-$RUNTIME.sha256"
tar xf "runtime-$RUNTIME.tar"
export PATH="$base/venv/bin:$PATH"
export PYTHONPATH="${OF3_SOURCE:-$STAGE/src}" PYTHONHASHSEED=42 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$base/cache" TMPDIR="$base" WANDB_MODE=disabled
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=''
cd "$PYTHONPATH"
srun --mpi=none --ntasks="$SLURM_NTASKS" --ntasks-per-node="$SLURM_NTASKS" --cpus-per-task=4 --label \
  --kill-on-bad-exit=1 python -m scripts.openbind.audit_loader "$STAGE" \
  "$STAGE/audit-$SLURM_JOB_ID" --epochs 2 --crop "$crop"
