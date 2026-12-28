#!/bin/bash
# bash stack_extra_quality.sh dry|check|submit repeat-XXXXXXXX repeat-YYYYYYYY worker-N
# First campaign 9459/9460, second campaign 9472/9473. Check is read-only.
set -euo pipefail
umask 077
[[ $# == 4 && $1 =~ ^(dry|check|submit)$ ]] || exit 2
[[ $2 =~ ^repeat-[a-zA-Z0-9]{8}$ && $3 =~ ^repeat-[a-zA-Z0-9]{8}$ ]] || exit 2
[[ $2 != "$3" && $4 =~ ^worker-[0-9]+$ ]] || exit 2
action=$1
cd "$(dirname "$0")/../../.."
tools=scripts/openbind/profiling
files=("$tools"/{stack_extra_quality,stack_receive_quality,receiver_pair,gate_pair,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack_extra_quality.sbatch)
bash -n "$tools"/stack_extra_quality.sbatch
python3 -I -B -S -c 'import ast,pathlib,sys
for p in sys.argv[1:]: ast.parse(pathlib.Path(p).read_bytes())' "${files[@]:0:8}"
digest=$(sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1)
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=preflight
exec 3>&2 2>/dev/null
trap 'if (( $? )); then echo "Index/gate panel failed during $phase" >&3; fi' EXIT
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
[[ $(< "$first/submission/ids") == $'baseline candidate-control 9459\ncandidate candidate-index 9460' ]]
[[ $(< "$second/submission/ids") == $'candidate candidate-unfused 9472\ncandidate candidate-gated 9473' ]]
phase=accounting
for job in 9459 9460 9472 9473; do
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
     if [[ $campaign == "$first" ]]; then
         core=5f35067e12feffe1d8c22815502890ec3f8689eb3f919dd5c69f0945163bd925
     else
         core=4d0522c20049facab515c8c5e4cb4f0be8bf25e0518e4e03cff6a964bd9be98a
     fi
     printf '%s  ../preflight/core\n' "$core" | sha256sum --quiet -c -
     sha256sum --quiet -c - <<'PANEL'
0d4666fd54291ded1ec0ade479717becc2457213ac180c1f59dc000a8ba868d6  scripts/openbind/profiling/quality.py
6979c5d96d6437b758514d0d1089d786bbf67abbab6c39323530e560902d0c7b  docs/research/baseline.py
PANEL
     sha256sum --quiet -c ../preflight/core
     sha256sum --quiet -c ../preflight/helpers)
    (cd "$campaign/candidate/src"
     sha256sum --quiet -c ../preflight/core
     sha256sum --quiet -c ../preflight/helpers)
done
# The gate baseline provides the archived evaluator and index reader.
# Include the earlier candidate for the historical index smoke checks.
tools=scripts/openbind/profiling
if [[ $action == check ]]; then
    reader=$(cat)
else
    [[ $action == submit ]]
    phase=staging
    folder=$(mktemp -d zip-eval-XXXXXXXX)
    files=("$tools"/{stack_extra_quality,stack_receive_quality,receiver_pair,gate_pair,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack_extra_quality.sbatch)
    (cd "$folder"
     tar xf - "${files[@]}"
     sha256sum "${files[@]}" > runner.sha256
     [[ $(sha256sum runner.sha256 | cut -d' ' -f1) == "$digest" ]])
    reader=$(< "$folder/$tools/gate_pair.py")
fi
phase=verification
# Check the same reader and rank entry points used for the worker export.
archive=$PWD/$second/baseline/src:$PWD/$first/candidate/src
printf '%s\n' "$reader" | sha256sum | grep -q '^63b8d244b36f720f222e2f2983e5164a9d75da2218ac817318648ded2476d2e6 '
printf '%s  %s\n' \
    5e4e0712b97410487103c68f4ff74bd7d2e1f69ae02e974e83181675c781dc14 "$second/baseline/src/$tools/receiver_pair.py" \
    cbc7f8c480c0bfdc883dfbb21d130247fe3573194eac23e30efd53023a7c37c8 "$second/baseline/src/$tools/stack_index_pair.py" \
    e7711fb52b642092e66f4dd38656efadcdfd5378f98826b81b54b43cf8e87484 "$first/candidate/src/$tools/stack_index_pair_rank.py" \
    1f07edf1d8e669765121fc32803c8ea3a4d8605c45861e31739ddeaf720932cd "$second/baseline/src/$tools/gate_rank.py" \
    f17d2ad952c916132f04fd9480129254ef45a69dcd08a66df0f3e33bf11bceb5 "$second/baseline/src/$tools/gate_fast.py" |
    sha256sum --quiet -c -
read_pair() {
    if [[ $1 == 9459 ]]; then
        PYTHONPATH="$archive" python3 -B -S -X pycache_prefix=/dev/null -c 'import json,sys
from pathlib import Path
from scripts.openbind.profiling import stack_index_pair
print(json.dumps(stack_index_pair.extract(Path.cwd(), *map(int,sys.argv[1:])),allow_nan=False))' "$1" "$2"
    else
        PYTHONPATH="$archive" python3 -B -S -X pycache_prefix=/dev/null - "$1" "$2" <<< "$reader"
    fi
}
verify_pair() (
    cd "$1"
    read_pair "$2" "$3" | python3 -I -B -S -c 'import hashlib,json,sys
from pathlib import Path
jobs = tuple(map(int,sys.argv[1:]))
index = jobs == (9459,9460)
roles=("control","indexed") if index else ("unfused","gated")
keys=("candidate-control","candidate-index") if index else ("candidate-unfused","candidate-gated")
entry="stack_index_pair_rank.py" if index else "gate_rank.py"
r=json.load(sys.stdin)
def pin(path):
    if not path.is_file() or path.resolve()!=path.absolute(): sys.exit(1)
    print(hashlib.sha256(path.read_bytes()).hexdigest(),path.absolute(),sep="  ")
if r["reference_job"] != 9310 or r["comparison"]["matched_samples"] != 1600: sys.exit(1)
if r["comparison"]["matched_replay_ranks"] != 8 or (index and r["smoke_job"] != 9452): sys.exit(1)
pin(Path("plan.json"))
for i,(role,key,job) in enumerate(zip(roles,keys,jobs)):
    base=Path("baseline" if job==9459 else "candidate")
    run=base/"runs"/f"compare-turbo-768-{job}"
    path=run/"checkpoints/last.ckpt"
    if r[role]["job"]!=job or not path.is_file() or path.resolve().parent!=path.parent.absolute(): sys.exit(1)
    if index:
        if r[role]["first_index_calls"] != 8*i or r[role]["receiver"]["timed"]["deliveries"] != 1440: sys.exit(1)
    else:
        counts=r[role]["coverage"]
        if (counts["rank_updates"],counts["fused_calls"],counts["grad_dense"]) != (1600*i,285792*i,83200*i): sys.exit(1)
    attempt=Path((base/"plan"/key).read_text().splitlines()[-1])
    if (attempt/"job").read_text().count("exec python scripts/openbind/profiling/"+entry)!=1: sys.exit(1)
    if (attempt/"tools"/entry).read_bytes()!=(base/"src/scripts/openbind/profiling"/entry).read_bytes(): sys.exit(1)
    pin(run/"verified.json")
    pin(attempt/"job")
    pin(attempt/"tools"/entry)' "$2" "$3"
)
proof=$(verify_pair "$first" 9459 9460 && verify_pair "$second" 9472 9473)
[[ $(wc -l <<< "$proof") == 14 ]]
if [[ $action == check ]]; then
    echo 'Verified completed index/gate jobs 9459/9460 and 9472/9473'
    exit 0
fi
cd "$folder"
printf '%s %s\n' "$first" "$second" > config
sha256sum config >> runner.sha256
printf '%s\n' "$proof" >> runner.sha256
ref=$STAGE/profiling/repeat-T5pUsjOY
sha256sum "$ref/plan.json" "$ref/candidate/runs/compare-turbo-768-9310/verified.json" \
    "$STAGE/profiling/repeat-uYiwwCXy/plan.json" \
    "$STAGE/runs/parent-cueq-384-8051/verified.json" "$STAGE/env/runtime-8399.sha256" >> runner.sha256
sha256sum --quiet -c runner.sha256
manifest=$(sha256sum runner.sha256 | cut -d' ' -f1)
for var in "${!SBATCH_@}"; do unset "$var"; done
phase=placement
idle_worker
phase=submit
printf '%s\n' "$folder"
sbatch --parsable -w "$worker" --chdir="$PWD" "$tools"/stack_extra_quality.sbatch "$manifest" | tee id
REMOTE
)
bash -n -c "$remote"
printf '9459/9460 + 9472/9473, 1 H100, 20 evaluations, runner %s\n' "$digest"
if [[ $action == dry ]]; then exit 0; fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -B -S -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$2" "$3" "$4" "$action" "$digest")
if [[ $action == check ]]; then
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" < "$tools"/gate_pair.py
else
    tar cf - "${files[@]}" | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
fi
