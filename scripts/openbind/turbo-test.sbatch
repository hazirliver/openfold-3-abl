#!/bin/bash
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
src="$PWD"
base=$(mktemp -d /tmp/ob0-turbo-test.XXXXXXXX)
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$base"' EXIT
cd "$base"
cp "$STAGE/env/runtime-$RUNTIME."{tar,sha256} .
sha256sum -c "runtime-$RUNTIME.sha256"
tar xf "runtime-$RUNTIME.tar"
export PYTHONPATH="$src" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2 TRITON_CACHE_DIR="$base/triton" XDG_CACHE_HOME="$base/cache"
cd "$src"
"$base/venv/bin/python" - <<'PYTEST'
import unittest
suite = unittest.defaultTestLoader.loadTestsFromName("scripts.openbind.profiling.test_turbo")
result = unittest.TextTestRunner(verbosity=2).run(suite)
if not result.wasSuccessful() or result.skipped or result.testsRun < 2:
    raise SystemExit("Incomplete TurboPairFormer GPU checks")
PYTEST
