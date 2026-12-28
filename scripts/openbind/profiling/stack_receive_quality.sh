#!/bin/bash
# bash stack_receive_quality.sh dry|check|submit repeat-XXXXXXXX repeat-YYYYYYYY worker-N
# First campaign 9357/9358, second campaign 9389/9390. Check is read-only.
set -euo pipefail
umask 077
[[ $# == 4 && $1 =~ ^(dry|check|submit)$ ]] || exit 2
[[ $2 =~ ^repeat-[a-zA-Z0-9]{8}$ && $3 =~ ^repeat-[a-zA-Z0-9]{8}$ ]] || exit 2
[[ $2 != "$3" && $4 =~ ^worker-[0-9]+$ ]] || exit 2
action=$1
cd "$(dirname "$0")/../../.."
tools=scripts/openbind/profiling
files=("$tools"/{stack_receive_quality,receiver_pair,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack_receive_quality.sbatch)
bash -n "$tools"/stack_receive_quality.sbatch
python3 -I -B -S -c 'import ast,pathlib,sys
for p in sys.argv[1:]: ast.parse(pathlib.Path(p).read_bytes())' "${files[@]:0:6}"
digest=$(sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1)
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=preflight
exec 3>&2 2>/dev/null
trap 'if (( $? )); then echo "Receiver panel failed during $phase" >&3; fi' EXIT
cd "$1"
first=$2
second=$3
worker=$4
action=$5
digest=$6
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
[[ -O $first && ! -L $first && -O $second && ! -L $second ]]
[[ $(< "$first/submission/ids") == $'candidate candidate-sync 9357\ncandidate candidate-receive 9358' ]]
[[ $(< "$second/submission/ids") == $'candidate candidate-sync 9389\ncandidate candidate-receive 9390' ]]
phase=accounting
for job in 9357 9358 9389 9390; do
    [[ $(sacct -nX -j "$job" -o State,ExitCode -P) == 'COMPLETED|0:0' ]]
done
idle_worker() {
    sinfo -p main -hN -t idle -o '%N %G' |
        awk -v w="$worker" '$1==w && /h100.*:8/ {ok=1} END {exit !ok}'
}
phase=placement
idle_worker
phase=verification
for campaign in "$first" "$second"; do
    (cd "$campaign/baseline/src"
     sha256sum --quiet -c - <<'PANEL'
4d0522c20049facab515c8c5e4cb4f0be8bf25e0518e4e03cff6a964bd9be98a  ../preflight/core
0d4666fd54291ded1ec0ade479717becc2457213ac180c1f59dc000a8ba868d6  scripts/openbind/profiling/quality.py
6979c5d96d6437b758514d0d1089d786bbf67abbab6c39323530e560902d0c7b  docs/research/baseline.py
PANEL
     sha256sum --quiet -c ../preflight/core
     sha256sum --quiet -c ../preflight/helpers)
done
# Both archived stacks omit the standalone receiver reader. Check reads
# just the reader on stdin. Submit verifies the complete private package.
tools=scripts/openbind/profiling
if [[ $action == check ]]; then
    reader=$(cat)
else
    [[ $action == submit ]]
    phase=staging
    folder=$(mktemp -d zip-eval-XXXXXXXX)
    files=("$tools"/{stack_receive_quality,receiver_pair,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack_receive_quality.sbatch)
    (cd "$folder"
     tar xf - "${files[@]}"
     sha256sum "${files[@]}" > runner.sha256
     [[ $(sha256sum runner.sha256 | cut -d' ' -f1) == "$digest" ]])
    reader=$(< "$folder/$tools/receiver_pair.py")
fi
phase=verification
# Bind both plans and all four verified receipts. Checkpoint bytes are
# read only on the allocated worker, before scoring and again on export.
archive=$PWD/$second/baseline/src
verify_pair() (
    cd "$1"
    PYTHONPATH="$archive" python3 -B -S -X pycache_prefix=/dev/null - "$2" "$3" <<< "$reader" |
        python3 -I -B -S -c 'import hashlib,json,sys
from pathlib import Path
sync, receive = map(int,sys.argv[1:])
r=json.load(sys.stdin)
def pin(path):
    if not path.is_file() or path.resolve()!=path.absolute(): sys.exit(1)
    print(hashlib.sha256(path.read_bytes()).hexdigest(),path.absolute(),sep="  ")
if r.get("receiver_loop",False) is not (sync == 9389): sys.exit(1)
if r["reference_job"] != 9310 or r["comparison"]["matched_samples"] != 1600: sys.exit(1)
pin(Path("plan.json"))
for role,job in (("sync",sync),("receive",receive)):
    run=Path("candidate/runs")/f"compare-turbo-768-{job}"
    path=run/"checkpoints/last.ckpt"
    if r[role]["job"]!=job or not path.is_file() or path.resolve().parent!=path.parent.absolute(): sys.exit(1)
    pin(run/"verified.json")' "$2" "$3"
)
proof=$(verify_pair "$first" 9357 9358 && verify_pair "$second" 9389 9390)
[[ $(wc -l <<< "$proof") == 6 ]]
if [[ $action == check ]]; then
    echo 'Verified completed receiver jobs 9357/9358 and 9389/9390'
    exit 0
fi
cd "$folder"
printf '%s %s\n' "$first" "$second" > config
sha256sum config >> runner.sha256
printf '%s\n' "$proof" >> runner.sha256
sha256sum --quiet -c runner.sha256
manifest=$(sha256sum runner.sha256 | cut -d' ' -f1)
for var in "${!SBATCH_@}"; do unset "$var"; done
phase=placement
idle_worker
phase=submit
printf '%s\n' "$folder"
sbatch --parsable -w "$worker" --chdir="$PWD" "$tools"/stack_receive_quality.sbatch "$manifest" | tee id
REMOTE
)
bash -n -c "$remote"
printf '9357/9358 + 9389/9390, 1 H100, 20 evaluations, runner %s\n' "$digest"
if [[ $action == dry ]]; then exit 0; fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -B -S -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$2" "$3" "$4" "$action" "$digest")
if [[ $action == check ]]; then
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" < "$tools"/receiver_pair.py
else
    tar cf - "${files[@]}" | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
fi
