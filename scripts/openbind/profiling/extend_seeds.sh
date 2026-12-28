#!/bin/bash
# Reuse the published endpoints and original baseline evaluator in a fresh folder.
set -euo pipefail
umask 077
action=${1:?dry, submit, or fetch}
local_suite=${2:?collected suite directory}
source_id=${3:?original repeat-* for dry/submit or seeds-* for fetch}
tools=$(cd "$(dirname "$0")" && pwd)
digest=$(sha256sum "$local_suite/comparison.json" | cut -d' ' -f1)
python3 -B "$tools/hopper_compare.py" "$local_suite" > /dev/null
if [[ $action == dry || $action == submit ]]; then
    [[ $source_id =~ ^repeat-[a-zA-Z0-9]{8}$ && ${4:?worker name} =~ ^worker-[0-9]+$ ]]
    worker=$4
    remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
cd "$1"
test -O pilot.env
set -a
source ./pilot.env >/dev/null
set +a
test "$STAGE" = "$PWD"
export RUNTIME=8399
test -s "env/runtime-$RUNTIME.tar"
test -s "env/runtime-$RUNTIME.sha256"
cd profiling
sinfo -N -t idle -p main -h -o '%N %G' | awk -v w="$4" '$1==w && /h100.*:8/{ok=1}END{exit !ok}'
folder=$(python3 -B - prepare "$2" --digest "$3")
[[ $folder =~ ^seeds-[a-zA-Z0-9_-]{8}$ ]]
cd "$folder"
export PAIR_ROOT="$PWD"
echo "$folder"
bash -n quality.sbatch
sbatch --parsable -w "$4" --time=00:55:00 --chdir="$PAIR_ROOT" -J of3-eval-seeds -o "$PAIR_ROOT/quality.log" quality.sbatch | tee id
REMOTE
)
    if [[ $action == dry ]]; then
        bash -n -c "$remote"
        echo "Validated suite $digest. No submission."
        exit 0
    fi
elif [[ $action == fetch ]]; then
    [[ $source_id =~ ^seeds-[a-zA-Z0-9_-]{8}$ ]]
    # Expand the positional arguments only on the remote shell.
    # shellcheck disable=SC2016
    remote='set -eu; cd "$1/profiling"; python3 -B - export "$2"'
    worker=none
else
    exit 2
fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ ]]
command=$(python3 -c 'import shlex,sys;print(shlex.join(sys.argv[1:]))' bash -c "$remote" bash "$OF3_STAGE" "$source_id" "$digest" "$worker")
transfer_evaluation() {
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" < "$tools/extend_seeds.py"
}
if [[ $action == submit ]]; then
    transfer_evaluation
else
    transfer_evaluation | python3 -B "$tools/extend_seeds.py" check "$local_suite"
fi
