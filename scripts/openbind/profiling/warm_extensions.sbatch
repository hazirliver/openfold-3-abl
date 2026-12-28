#!/bin/bash
#SBATCH --partition=main
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=00:12:00
#SBATCH --job-name=of3-warm-extensions
#SBATCH --output=warm-%j.log
#SBATCH --no-requeue
set -euo pipefail
umask 077
[[ $# == 3 && $1 =~ ^[a-f0-9]{64}$ && $2 =~ ^repeat-[a-zA-Z0-9]{8}$ && $3 == 8 ]]
[[ $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 8 ]]
cd "$SLURM_SUBMIT_DIR"
scontrol show hostnames "$SLURM_JOB_NODELIST" | cmp - nodes
[[ $(sha256sum inputs.sha256 | cut -d' ' -f1) == "$1" ]]
sha256sum --quiet -c inputs.sha256
base=$(mktemp -d /tmp/of3-extensions.XXXXXXXX)
trap 'python3 -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$base"' EXIT
cd "$STAGE/profiling/$2"
sha256sum --quiet -c - <<'PINS'
cec22f1dd60ae94e9e6b3403f39306775e451f249cfe2bf1e7fad9f02cc79622  plan.json
510a1c11a081a4eb839e59f531565177cc78e2cb2a501d214df4cbcdeb479bc4  candidate/preflight/core
d377b3c89339836a9d27fdf56eefe4033ccf1cb1f5a24802dcb50679efdea7c0  candidate/preflight/helpers
PINS
cd candidate/src
sha256sum --quiet -c ../preflight/core ../preflight/helpers
export PYTHONPATH="$PWD"
cd "$base"
cp "$STAGE/env/runtime-8399."{tar,sha256} .
sha256sum --quiet -c runtime-8399.sha256
tar xf runtime-8399.tar
export PATH="$base/venv/bin:/usr/local/cuda/bin:$PATH"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
export TMPDIR="$base" XDG_CACHE_HOME="$base/cache" TRITON_CACHE_DIR="$base/triton"
cd "$SLURM_SUBMIT_DIR"
python -B warm_extensions.py
test -s metrics.json
sha256sum metrics.json > measured.sha256
