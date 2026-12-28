#!/bin/bash
# CPU-only digest and delivery comparison. Stages no user working-tree edits.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
action=${1:?dry or submit}
case $action in dry|submit) ;; *) exit 2 ;; esac
experiment=${2:?input experiment}
case $experiment in prefetch-4|prefetch-8|prefetch-12|msa-parallel|pack-perms|msa-readinto|msa-readinto-12|pack-readinto|worker-cost|archive-cost|zip-prefix|zip-full|zip-wide-prefix|zip-wide-full|zip-wide-12-full) ;; *) exit 2 ;; esac
worker=${3:?worker name}
[[ $worker =~ ^worker-[0-9]+$ ]]
tmp=$(mktemp -d)
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$tmp"' EXIT
python3 -B - "$tmp" "$experiment" <<'PY'
from pathlib import Path
import sys
from scripts.openbind.profiling import rerun
root = Path(sys.argv[1]) / "snapshot"
root.mkdir()
experiment = sys.argv[2]
depth = 8
if experiment in ("msa-readinto-12", "zip-wide-12-full"):
    experiment, depth = "msa-readinto", 12
elif experiment in ("worker-cost", "archive-cost", "zip-prefix", "zip-full", "zip-wide-prefix", "zip-wide-full"):
    experiment = "msa-readinto"
if experiment in ("pack-perms", "msa-readinto", "pack-readinto"):
    plan = rerun.prepare(root, "suite", rerun.BASE, 1, experiment=experiment,
                         candidate="cueq", shared_prefetch=depth, turbo_runtime=8399,
                         matched_screen=True)
    if experiment == "msa-readinto":
        stock = "9825fab601fc56e59ad2d6fbc5887306ec4f51d29cae10391508ad3d1b872935"
        if (plan["loader_sha256"] != rerun.READER_LOADERS[depth]
                or plan["changes"] != {rerun.EXPERIMENTS[experiment]: [stock, rerun.READER_SHA256]}
                or plan["shared_prefetch"] != depth):
            raise ValueError("Unexpected loader or archive reader source")
    print("shared_prefetch", plan["shared_prefetch"], plan["loader_sha256"])
else:
    plan = rerun.prepare(root, "S01", rerun.BASE, 1, experiment=experiment)
print(plan["experiment"], plan["changes"])
PY
cp scripts/openbind/audit_loader.py scripts/openbind/profiling/prefetch_parity.{py,sbatch} "$tmp"
if [[ $experiment == worker-cost || $experiment == archive-cost ]]; then
    cp "scripts/openbind/profiling/${experiment/-/_}.py" "$tmp"
fi
if [[ $experiment == zip-* ]]; then
    cp scripts/openbind/profiling/{zip_stream,zip_replay,archive_cost}.py "$tmp"
fi
if [[ $experiment == zip-wide-* ]]; then
    patch --silent --batch --fuzz=0 --reject-file=- "$tmp/archive_cost.py" < scripts/openbind/profiling/zip-wide.patch
fi
cd "$tmp"
if [[ $experiment == zip-* ]]; then
    python3 -B - "$experiment" <<'CAPS'
import sys
import archive_cost
from prefetch_parity import stream_limits
print("Replay limits (MiB)", stream_limits(sys.argv[1], archive_cost))
CAPS
fi
bash -n prefetch_parity.sbatch
for side in baseline candidate; do
    (cd "snapshot/$side/src" && sha256sum --quiet -c ../preflight/core ../preflight/helpers)
done
sha256sum -- *.py *.sbatch snapshot/plan.json > sha256sums
sha256sum sha256sums
[[ $action == submit ]] || exit 0
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ ]]
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
cd "$1"
test -O pilot.env
set -a
source ./pilot.env >/dev/null
set +a
test "$STAGE" = "$PWD"
if [[ $3 == pack-perms || $3 == msa-readinto || $3 == msa-readinto-12 || $3 == pack-readinto || $3 == worker-cost || $3 == archive-cost || $3 == zip-* ]]; then
    export RUNTIME=8399
    test -s "env/runtime-$RUNTIME.tar"
    test -s "env/runtime-$RUNTIME.sha256"
fi
sinfo -p main -N -h -t idle -o '%N' | grep -Fxq "$2"
d=$(mktemp -d "$STAGE/profiling/parity-XXXXXXXX")
cd "$d"
tar xzf -
sha256sum --quiet -c sha256sums
export PAIR_ROOT="$d/snapshot"
echo "${d##*/}"
if [[ $3 == zip-full || $3 == zip-wide-full || $3 == zip-wide-12-full ]]; then
    sbatch --parsable -w "$2" --time=01:00:00 -J "of3-$3" prefetch_parity.sbatch "$3" | tee id
elif [[ $3 == worker-cost || $3 == archive-cost || $3 == zip-prefix || $3 == zip-wide-prefix ]]; then
    sbatch --parsable -w "$2" --time=00:30:00 -J "of3-$3" prefetch_parity.sbatch "$3" | tee id
else
    sbatch --parsable -w "$2" -J "of3-$3-cpu" prefetch_parity.sbatch | tee id
fi
REMOTE
)
command=$(python3 -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' bash -c "$remote" bash "$OF3_STAGE" "$worker" "$experiment")
tar czf - . | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
