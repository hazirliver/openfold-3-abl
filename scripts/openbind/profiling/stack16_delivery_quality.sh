#!/bin/bash
# bash stack16_delivery_quality.sh dry|check|submit repeat-SMAZjsTY worker-N
# Synchronous 9551 then background delivery 9552 on 16 ranks. Check is read-only.
set -euo pipefail
umask 077
[[ $# == 3 && $1 =~ ^(dry|check|submit)$ ]] || exit 2
[[ $2 == repeat-SMAZjsTY ]] || exit 2
[[ $3 =~ ^worker-[0-9]+$ ]] || exit 2
action=$1
cd "$(dirname "$0")/../../.."
tools=scripts/openbind/profiling
files=("$tools"/{stack16_delivery_quality,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack16_delivery_quality.sbatch)
bash -n "$tools"/stack16_delivery_quality.sbatch
python3 -I -B -S -c 'import ast,pathlib,sys
for p in sys.argv[1:]: ast.parse(pathlib.Path(p).read_bytes())' "${files[@]:0:5}"
digest=$(sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1)
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=preflight
exec 3>&2 2>/dev/null
trap 'if (( $? )); then echo "Two-host delivery panel failed during $phase" >&3; fi' EXIT
cd "$1"
campaign=$2
worker=$3
action=$4
digest=$5
[[ -O pilot.env && ! -L pilot.env ]]
set -a
# shellcheck source=/dev/null
source ./pilot.env >/dev/null
set +a
[[ $STAGE == "$PWD" && ! -L profiling ]]
export RUNTIME=8399
test -s env/runtime-8399.tar
test -s env/runtime-8399.sha256
cd profiling
[[ $campaign == repeat-SMAZjsTY && -d $campaign && -O $campaign && ! -L $campaign ]]
[[ $(< "$campaign/submission/ids") == $'candidate candidate-scale-sync 9551\ncandidate candidate-scale-receive 9552' ]]
phase=accounting
for job in 9551 9552; do
    [[ $(sacct -nX -j "$job" -o State,ExitCode -P) == 'COMPLETED|0:0' ]]
done
idle_worker() {
    sinfo -p main -hN -t idle -o '%N %G' |
        awk -v w="$worker" '$1==w && /h100.*:8/ {ok=1} END {exit !ok}'
}
phase=placement
idle_worker
phase=verification
for side in baseline candidate; do
    (cd "$campaign/$side/src"
     if [[ $side == baseline ]]; then
         core=4d0522c20049facab515c8c5e4cb4f0be8bf25e0518e4e03cff6a964bd9be98a
     else
         core=5f35067e12feffe1d8c22815502890ec3f8689eb3f919dd5c69f0945163bd925
     fi
     printf '%s  ../preflight/core\n' "$core" | sha256sum --quiet -c -
     sha256sum --quiet -c - <<'PINS'
0d4666fd54291ded1ec0ade479717becc2457213ac180c1f59dc000a8ba868d6  scripts/openbind/profiling/quality.py
6979c5d96d6437b758514d0d1089d786bbf67abbab6c39323530e560902d0c7b  docs/research/baseline.py
ed9e2080df221e1a8d36184d70da53ef1593acf641d01d7976cda14c744a8c83  scripts/openbind/profiling/stack16.py
b2ca0f35955dd180baff1c4f46bc0e22e920e594baf1e1c7d120e79d762fdb71  scripts/openbind/profiling/stack16_delivery.py
ddf7621ccea7eb89958e54578615839d1bfca7f2f3b1a458d3542f4e6d74c965  scripts/openbind/profiling/stack16_delivery_rank.py
a011849bb73d7e793413cfa547257ef70bc623de36db458540bcdf8d6f4fffe5  scripts/openbind/profiling/queue_thread.py
cfb6bac959be42e93a8c2a6bae8e488269e9a46e40331264781a4be3100d5a1c  scripts/openbind/profiling/receive_rank.py
68f2d0b993cd359ed3a045b0ac9d7e31f2b3eb4214719fb4ed498daab671529d  scripts/openbind/profiling/hopper_tails.py
PINS
     sha256sum --quiet -c ../preflight/core
     sha256sum --quiet -c ../preflight/helpers)
done
# Read only the approved two-tree comparison. Hash checkpoint bytes on the worker.
proof=$(python3 -I -B -S -X pycache_prefix=/dev/null - "$campaign" <<'VERIFY'
import hashlib, sys
from pathlib import Path
root = Path.cwd()/sys.argv[1]
sys.path.insert(0, str(root/"baseline/src"))
from scripts.openbind.profiling import stack16_delivery as pair, compare_runs
def pin(path):
    if not path.is_file() or path.resolve()!=path: sys.exit(1)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path, sep="  ")
result = pair.extract(root, 9551, 9552)
if result["reference_job"] != 9368 or result["smoke_job"] != 9367: sys.exit(1)
if (result["updates"], result["timed_updates"]) != (200, 180): sys.exit(1)
if result["matched_samples"] != 3200 or result["compiled_calls_per_arm"] != 102400: sys.exit(1)
if result["matched_chunk_heights"] != 3200 or result["matched_prefix_heights"] != 80: sys.exit(1)
if "receiver" in result["sync"]: sys.exit(1)
if result["receive"]["receiver"]["warmup"]["deliveries"] != 320: sys.exit(1)
if result["receive"]["receiver"]["timed"]["deliveries"] != 2880: sys.exit(1)
stage = root.parents[1]
pin(root/"plan.json")
pin((stage/pair.SMOKE).parents[2]/"plan.json")
pin((stage/pair.CONTROL).parents[2]/"plan.json")
pin(stage/pair.CONTROL/"verified.json")
pin(stage/pair.rerun.GRAPH_REFERENCE/"verified.json")
pin(stage/pair.stack16.PARENT/"verified.json")
pin(stage/"env/runtime-8399.sha256")
for side in ("baseline", "candidate"):
    pin(root/side/"preflight/core")
    pin(root/side/"preflight/helpers")
for i,(role,job) in enumerate((("sync",9551), ("receive",9552))):
    attempt = compare_runs.attempt(root, "candidate", pair.KEYS[i])
    run = compare_runs.run_path(attempt)
    path = run/"checkpoints/last.ckpt"
    if not path.is_file() or path.resolve().parent != path.parent: sys.exit(1)
    if result[role]["job"] != job: sys.exit(1)
    pin(run/"verified.json")
    pin(run/"summary.json")
    pin(attempt/"job")
    pin(attempt/"tools"/pair.ENTRY)
VERIFY
)
[[ $(wc -l <<< "$proof") == 19 ]]
if [[ $action == check ]]; then
    echo 'Verified completed two-host delivery jobs 9551/9552'
    exit 0
fi
[[ $action == submit ]]
phase=staging
folder=$(mktemp -d zip-eval-XXXXXXXX)
cd "$folder"
tools=scripts/openbind/profiling
files=("$tools"/{stack16_delivery_quality,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack16_delivery_quality.sbatch)
tar xf - "${files[@]}"
sha256sum "${files[@]}" > runner.sha256
[[ $(sha256sum runner.sha256 | cut -d' ' -f1) == "$digest" ]]
printf '%s\n' "$campaign" > config
sha256sum config >> runner.sha256
printf '%s\n' "$proof" >> runner.sha256
sha256sum --quiet -c runner.sha256
manifest=$(sha256sum runner.sha256 | cut -d' ' -f1)
for var in "${!SBATCH_@}"; do unset "$var"; done
phase=placement
idle_worker
phase=submit
printf '%s\n' "$folder"
sbatch --parsable -w "$worker" --chdir="$PWD" "$tools"/stack16_delivery_quality.sbatch "$manifest" | tee id
REMOTE
)
bash -n -c "$remote"
printf '9551/9552, 1 H100, 10 evaluations, runner %s\n' "$digest"
if [[ $action == dry ]]; then exit 0; fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -B -S -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$2" "$3" "$action" "$digest")
if [[ $action == check ]]; then
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" </dev/null
else
    tar cf - "${files[@]}" | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
fi
