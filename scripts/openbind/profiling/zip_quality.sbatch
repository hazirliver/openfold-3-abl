#!/bin/bash
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --mem=96G
#SBATCH --time=01:15:00
#SBATCH --no-requeue
# The training snapshots and evaluation source are read only.
set -euo pipefail
umask 077
ulimit -n 65536
work=$PWD
[[ $work == "$STAGE"/profiling/zip-eval-???????? && $RUNTIME == 8399 ]]
sha256sum --quiet -c runner.sha256
read -r campaign depth job < config
[[ $campaign =~ ^repeat-[a-zA-Z0-9]{8}$ && $depth =~ ^(8|12)$ && $job =~ ^[1-9][0-9]*$ ]]
export PYTHONPATH="$STAGE/profiling/$campaign/candidate/src"
cd "$PYTHONPATH"
sha256sum --quiet -c ../preflight/core
sha256sum --quiet -c ../preflight/helpers
cd "$STAGE"
sha256sum --quiet -c pilot.verified
base=$(mktemp -d /tmp/of3-zip-eval.XXXXXXXX)
trap 'python3 -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$base"' EXIT
cd "$base"
cp "$STAGE/env/runtime-$RUNTIME."{tar,sha256} .
sha256sum -c "runtime-$RUNTIME.sha256"
tar xf "runtime-$RUNTIME.tar"
export PATH="$base/venv/bin:$PATH"
export TMPDIR="$base" XDG_CACHE_HOME="$base/cache" PYTHONNOUSERSITE=1
export TRITON_CACHE_DIR="$base/triton" TORCHINDUCTOR_CACHE_DIR="$base/inductor"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=42 WANDB_MODE=disabled
export OF3_TRIANGLE_BACKEND=native
cd "$work"
python -B zip_quality.py prepare "../$campaign" "$depth" > "$base/queue"
python -B -c 'import sys,json; sys.exit(json.load(open("manifest.json"))["analysis_job"] != int(sys.argv[1]))' "$job"
[[ $(wc -l < "$base/queue") == 30 ]]
while read -r index side seed; do
    [[ $index =~ ^[1-3]$ && $side =~ ^(baseline|candidate)$ && $seed =~ ^[0-4]$ ]]
    srun -N1 -n1 --mpi=none python -B zip_quality.py score "$index" "$side" "$seed" </dev/null
done < "$base/queue"
python -B zip_quality.py export > result.json
sha256sum --quiet -c runner.sha256
touch verified
