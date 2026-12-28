#!/bin/bash
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
ulimit -n 65536
cd "$PAIR_ROOT/baseline/src"
sha256sum --quiet -c ../preflight/core
sha256sum --quiet -c ../preflight/helpers
base=$(mktemp -d /tmp/of3-eval.XXXXXXXX)
trap 'python3 -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$base"' EXIT
cd "$base"
cp "$STAGE/env/runtime-$RUNTIME."{tar,sha256} .
sha256sum -c "runtime-$RUNTIME.sha256"
tar xf "runtime-$RUNTIME.tar"
export PATH="$base/venv/bin:$PATH" PYTHONPATH="$PAIR_ROOT/baseline/src"
export TMPDIR="$base" XDG_CACHE_HOME="$base/cache" PYTHONNOUSERSITE=1
export TRITON_CACHE_DIR="$base/triton" TORCHINDUCTOR_CACHE_DIR="$base/inductor"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=42 WANDB_MODE=disabled
# All checkpoints use the same evaluation path, including shared hybrid trials.
export OF3_TRIANGLE_BACKEND=native
cd "$STAGE"
sha256sum --quiet -c pilot.verified
cd "$PYTHONPATH"
tools=scripts/openbind/profiling
# Use a fresh process per checkpoint and seed to reset Lightning and RNG state.
python "$tools/quality.py" "$PAIR_ROOT" > "$base/queue"
while read -r arm seed; do
    srun -N1 -n1 --mpi=none python "$tools/quality.py" "$PAIR_ROOT" "$arm" "$seed" </dev/null
done < "$base/queue"
python "$tools/suite.py" "$PAIR_ROOT" --quality
