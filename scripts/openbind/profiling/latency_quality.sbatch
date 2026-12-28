#!/bin/bash
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:20:00
#SBATCH --job-name=of3-eval
#SBATCH --output=eval-%j.log
#SBATCH --no-requeue
set -euo pipefail
umask 077
ulimit -n 65536
[[ $# == 3 && $1 =~ ^[a-f0-9]{64}$ && $2 =~ ^repeat-[a-zA-Z0-9]{8}$ && $3 == 1 ]]
[[ $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 1 && $SLURM_CPUS_PER_TASK == 8 ]]
cd "$SLURM_SUBMIT_DIR"
scontrol show hostnames "$SLURM_JOB_NODELIST" | cmp - nodes
printf '%s  inputs.sha256\n' "$1" | sha256sum --quiet -c -
sha256sum --quiet -c inputs.sha256
base=$(mktemp -d /tmp/of3-eval.XXXXXXXX)
trap 'python3 -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$base"' EXIT
cd "$STAGE"
sha256sum --quiet -c pilot.verified
root="$STAGE/profiling/$2"
cd "$root"
sha256sum --quiet -c - <<'PINS'
cec22f1dd60ae94e9e6b3403f39306775e451f249cfe2bf1e7fad9f02cc79622  plan.json
4d0522c20049facab515c8c5e4cb4f0be8bf25e0518e4e03cff6a964bd9be98a  baseline/preflight/core
d377b3c89339836a9d27fdf56eefe4033ccf1cb1f5a24802dcb50679efdea7c0  baseline/preflight/helpers
PINS
cd baseline/src
sha256sum --quiet -c ../preflight/core ../preflight/helpers
export PYTHONPATH="$PWD"
cd "$base"
cp "$STAGE/env/runtime-8399."{tar,sha256} .
sha256sum --quiet -c runtime-8399.sha256
tar xf runtime-8399.tar
export PATH="$base/venv/bin:$PATH" RUNTIME=8399
export TMPDIR="$base" XDG_CACHE_HOME="$base/cache" PYTHONPYCACHEPREFIX="$base/pycache"
export TRITON_CACHE_DIR="$base/triton" TORCHINDUCTOR_CACHE_DIR="$base/inductor"
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=42 WANDB_MODE=disabled OF3_TRIANGLE_BACKEND=native
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
driver=scripts.openbind.profiling.latency_quality
python -B -m "$driver" prepare "$root"
sha256sum manifest.json inputs.sha256 > "$base/checks"
for seed in 0 1 2 3 4; do
    sha256sum --quiet -c "$base/checks" inputs.sha256
    srun -N1 -n1 --mpi=none python -B -m "$driver" score "$root" "$seed" </dev/null
done
sha256sum --quiet -c "$base/checks" inputs.sha256
python -B -m "$driver" export "$root" > "$base/result.json"
cp "$base/result.json" result.json
sha256sum result.json > measured.sha256
touch verified
