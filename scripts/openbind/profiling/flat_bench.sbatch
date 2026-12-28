#!/bin/bash
#SBATCH --partition=main
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=00:09:00
#SBATCH --job-name=of3-grad-timing
#SBATCH --output=gradient-%j.log
#SBATCH --no-requeue
set -euo pipefail
umask 077
[[ $# == 3 && $1 =~ ^[a-f0-9]{64}$ && $2 =~ ^repeat-[a-zA-Z0-9]{8}$ && $3 =~ ^[48]$ ]]
[[ $SLURM_JOB_NUM_NODES:$3 =~ ^(1:8|2:4|2:8)$ ]]
cd "$SLURM_SUBMIT_DIR"
scontrol show hostnames "$SLURM_JOB_NODELIST" | sort | cmp - nodes
[[ $(sha256sum inputs.sha256 | cut -d' ' -f1) == "$1" ]]
sha256sum --quiet -c inputs.sha256
export PROBE_DIR=$PWD
export BENCH_GPU=$3
export BENCH_ADDRESS
BENCH_ADDRESS=$(head -1 nodes)
export BENCH_PORT=$((20000 + SLURM_JOB_ID % 20000))
cd "$STAGE/profiling/$2"
sha256sum --quiet -c - <<'PINS'
cec22f1dd60ae94e9e6b3403f39306775e451f249cfe2bf1e7fad9f02cc79622  plan.json
510a1c11a081a4eb839e59f531565177cc78e2cb2a501d214df4cbcdeb479bc4  candidate/preflight/core
d377b3c89339836a9d27fdf56eefe4033ccf1cb1f5a24802dcb50679efdea7c0  candidate/preflight/helpers
PINS
cd candidate/src
sha256sum --quiet -c ../preflight/core ../preflight/helpers
export PYTHONPATH="$PWD:$PROBE_DIR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 WANDB_MODE=disabled
cd "$PROBE_DIR"
srun --ntasks-per-node=1 --mpi=none --gpu-bind=none --kill-on-bad-exit=1 bash -ec '
    set -uo pipefail
    base=$(mktemp -d /tmp/of3-flat.XXXXXXXX)
    cleanup() {
        /usr/bin/python3 -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$base"
    }
    trap cleanup EXIT
    cd "$base"
    cp "$STAGE/env/runtime-8399."{tar,sha256} .
    sha256sum --quiet -c runtime-8399.sha256
    tar xf runtime-8399.tar
    export PATH="$base/venv/bin:$PATH" TMPDIR="$base" XDG_CACHE_HOME="$base/cache"
    cd "$PROBE_DIR"
    python -B -m torch.distributed.run --master-addr="$BENCH_ADDRESS" \
        --master-port="$BENCH_PORT" --node-rank="$SLURM_NODEID" --nnodes="$SLURM_JOB_NUM_NODES" \
        --nproc-per-node="$BENCH_GPU" flat_bench.py
'
test -s metrics.json
sha256sum metrics.json > measured.sha256
