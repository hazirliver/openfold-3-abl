#!/bin/bash
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:8
#SBATCH --mem=512G
#SBATCH --time=01:30:00
#SBATCH --no-requeue

# See docs/research/pilot.md. Each submission uses a fresh output directory.
set -euo pipefail
umask 077
ulimit -n 65536
: "${STAGE:?absolute shared stage}" "${RUNTIME:?runtime build number}"
stage=${1:?stage}
backend=${2:-cueq}
export OF3_TRIANGLE_BACKEND="$backend"
crop=${3:-384}
source_run=${4:-}
precision=${5:-high}
[[ "$STAGE" = /* && "$RUNTIME" =~ ^[0-9]+$ ]]
[[ "$crop" =~ ^(384|640|768)$ && "$precision" =~ ^(high|highest)$ ]]
[[ "$backend" =~ ^(native|cueq|triton|turboatt|turbomul|turbo)$ ]]
n=8
steps=5
epochs=1
subset=tiny
weights="$STAGE/of3-ob-2025-06-30-174k.pt"
case "$stage" in
  test|smoke) n=1 ;;
  node) ;;
  continuous|replay) steps=10; epochs=2 ;;
  parent) steps=200; subset=pilot ;;
  compare) steps=400; epochs=2; subset=pilot ;;
  *) exit 2 ;;
esac
nodes=$SLURM_JOB_NUM_NODES
if [[ $nodes == 2 ]]; then
  [[ $stage == compare || $stage == parent ]]
  n=${OF3_PER_NODE:-8}
  [[ $n == 4 || $n == 8 ]]
else
  [[ $nodes == 1 ]]
fi
[[ "$SLURM_NTASKS" -eq $((nodes*n)) ]]
if [[ "$stage" = replay || "$stage" = compare ]]; then
  [[ "$source_run" =~ ^[a-zA-Z0-9_.-]+$ && "$source_run" != .* ]]
  prev="$STAGE/runs/$source_run"
  test -s "$prev/verified.json"
  weights="$prev/checkpoints/last.ckpt"
  expected=$(python3 -c 'import sys,json;print(json.load(open(sys.argv[1]))["sha256"])' "$prev/verified.json")
  echo "$expected  $weights" | sha256sum -c -
fi
test -f "$weights"
test -s "$STAGE/$subset.sha256"
cd "$STAGE"
if [[ $subset = pilot ]]; then
  sha256sum -c pilot.verified
fi
run="$STAGE/runs/$stage-$backend-$crop-$SLURM_JOB_ID"
echo "Starting $stage $backend $crop on $SLURM_NTASKS GPU(s) in $run"
base=$(mktemp -d /tmp/ob0-run.XXXXXXXX)
if [[ $nodes == 2 ]]; then
  # Scratch is host-local. Use a single exclusive random directory on each host.
  other=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | tail -1)
  [[ $other != "$SLURMD_NODENAME" ]]
  export base
  srun -N1 -n1 -w "$other" --exact --mpi=none --kill-on-bad-exit=1 bash -ec '
    umask 077
    mkdir "$base"
    cd "$base"
    cp "$STAGE/env/runtime-$RUNTIME."{tar,sha256} .
    sha256sum -c "runtime-$RUNTIME.sha256"
    tar xf "runtime-$RUNTIME.tar"
  '
fi
clean_pilot_scratch() {
  if [[ $nodes == 2 ]]; then
    srun -N1 -n1 -w "$other" --exact --mpi=none /usr/bin/python3 -c 'import shutil,sys; shutil.rmtree(sys.argv[1])' "$base" || echo "Remote scratch cleanup failed" >&2
  fi
  /usr/bin/python3 -c 'import shutil,sys; shutil.rmtree(sys.argv[1])' "$base"
}
trap clean_pilot_scratch EXIT
cp "env/runtime-$RUNTIME."{tar,sha256} "$base/"
cd "$base"
sha256sum -c "runtime-$RUNTIME.sha256"
tar xf "runtime-$RUNTIME.tar"
export PATH="$base/venv/bin:$PATH"
export PYTHONPATH="$STAGE/src"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$base/cache" TMPDIR="$base" WANDB_MODE=disabled
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
export TRITON_CACHE_DIR="$base/triton" TORCHINDUCTOR_CACHE_DIR="$base/inductor"
export TORCH_EXTENSIONS_DIR="$base/extensions" PYTHONHASHSEED=42
cd "$STAGE/src"
if [[ "$stage" = test ]]; then
  mkdir "$run"
  OPENFOLD_PDB_SUBSET_DIR="$STAGE/tiny" python -m pytest -rs --skip-ccd-update \
    -o addopts='' -p no:cacheprovider openfold3/tests/test_training_full.py -k smoke \
    2>&1 | tee "$run/pytest.log"
  grep -q '1 passed' "$run/pytest.log"
  exit 0
fi
python docs/research/baseline.py "$stage" "$STAGE/$subset/train_pdb_subset.yaml" \
  "$weights" "$run" --backend "$backend" --crop "$crop" --precision "$precision" --nodes "$nodes" --per-node "$n" --seed "${OF3_TRAIN_SEED:-42}"
sha256sum "$run/runner.yaml" "$STAGE/$subset.sha256" scripts/openbind/{metrics,dispatch,pilot_rank,replay,turbo}.py > "$run/inputs.sha256"
if [[ -n "${expected:-}" ]]; then
  echo "$expected  $weights" >> "$run/inputs.sha256"
else
  cat "$STAGE/weights.sha256" >> "$run/inputs.sha256"
fi
cp "$STAGE/env/runtime-$RUNTIME.sha256" "$run/"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
srun -N"$nodes" -n"$SLURM_NTASKS" --ntasks-per-node="$n" -c"$SLURM_CPUS_PER_TASK" \
  --mpi=none --gpu-bind=none --cpu-bind=cores --label --kill-on-bad-exit=1 \
  /bin/bash -ec '
    export TRITON_CACHE_DIR="$TRITON_CACHE_DIR/$SLURM_LOCALID"
    export TORCHINDUCTOR_CACHE_DIR="$TORCHINDUCTOR_CACHE_DIR/$SLURM_LOCALID"
    exec python scripts/openbind/pilot_rank.py "$1"
  ' ob0 "$run/runner.yaml"
echo "Checking the full checkpoint after $steps updates"
python scripts/openbind/summarize.py "$run" > "$run/summary.json"
cat "$run/summary.json"
CUDA_VISIBLE_DEVICES='' python scripts/openbind/verify_checkpoint.py \
  "$run/checkpoints/last.ckpt" --step "$steps" --next-epoch "$epochs" \
  --compare "$weights" > "$run/verified.json.part"
cat "$run/verified.json.part"
python - "$run/verified.json.part" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    result = json.load(stream)
if not all(result[k]["trunk_max_abs"] > 0 for k in ("online_delta", "ema_delta")):
    raise RuntimeError("Online or EMA trunk did not change")
PY
mv "$run/verified.json.part" "$run/verified.json"
echo "Verified $stage $backend $crop"
