#!/bin/bash
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
# Submit from the private stage with STAGE exported and the pins directory as $1.
set -euo pipefail
umask 077
uv="$STAGE/env/data/bin/uv"
pins=$(realpath "${1:?directory containing constraints-cu128.txt}")
base=$(mktemp -d /tmp/ob0-turbo.XXXXXXXX)
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$base"' EXIT
cd "$base"
export UV_CACHE_DIR="$base/cache" UV_PYTHON_INSTALL_DIR="$base/python"
export UV_HTTP_TIMEOUT=240 UV_LINK_MODE=copy UV_SYSTEM_CERTS=true
export TMPDIR="$base" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$uv" python install --no-bin 3.14.11
cp -a "$UV_PYTHON_INSTALL_DIR/cpython-3.14.11-linux-x86_64-gnu" venv
# Pack the interpreter too. venv/bin/python must work on a different worker.
"$uv" pip install --python "$base/venv/bin/python" --break-system-packages \
    -r "$pins/constraints-cu128.txt" -r "$pins/turbo-requirements.txt"
"$uv" pip check --python "$base/venv/bin/python"
export PYTHONPATH="$STAGE/src"
venv/bin/python - <<'PY'
import torch, turbopairformer, sys
from openfold3.entry_points.experiment_runner import TrainingExperimentRunner
from turbopairformer import turbo_attention, turbo_trimul
print(sys.version, torch.__version__, torch.version.cuda, turbopairformer.__version__)
assert torch.version.cuda == "12.8"
PY
out="$STAGE/env"
name=runtime-$SLURM_JOB_ID
"$uv" pip freeze --python "$base/venv/bin/python" > "$out/installed-$SLURM_JOB_ID.txt"
test ! -e "$out/$name.tar"
tar cf "$out/$name.tar.partial" venv
cd "$out"
mv "$name.tar.partial" "$name.tar"
sha256sum "$name.tar" > "$name.sha256"
cat "$name.sha256"
