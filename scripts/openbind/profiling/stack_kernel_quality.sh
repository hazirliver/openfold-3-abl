#!/bin/bash
# bash stack_kernel_quality.sh dry|check|submit repeat-XXXXXXXX repeat-YYYYYYYY worker-N
# First campaign 9409/9410, second campaign 9421/9422. Check is read-only.
set -euo pipefail
umask 077
[[ $# == 4 && $1 =~ ^(dry|check|submit)$ ]] || exit 2
[[ $2 =~ ^repeat-[a-zA-Z0-9]{8}$ && $3 =~ ^repeat-[a-zA-Z0-9]{8}$ ]] || exit 2
[[ $2 != "$3" && $4 =~ ^worker-[0-9]+$ ]] || exit 2
action=$1
cd "$(dirname "$0")/../../.."
tools=scripts/openbind/profiling
files=("$tools"/{stack_kernel_quality,stack_receive_quality,receiver_pair,residual_pair,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack_kernel_quality.sbatch)
bash -n "$tools"/stack_kernel_quality.sbatch
python3 -I -B -S -c 'import ast,pathlib,sys
for p in sys.argv[1:]: ast.parse(pathlib.Path(p).read_bytes())' "${files[@]:0:8}"
digest=$(sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1)
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=preflight
exec 3>&2 2>/dev/null
trap 'if (( $? )); then echo "Kernel panel failed during $phase" >&3; fi' EXIT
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
[[ $(< "$first/submission/ids") == $'candidate candidate-stock 9409\ncandidate candidate-pack 9410' ]]
[[ $(< "$second/submission/ids") == $'candidate candidate-plain 9421\ncandidate candidate-fused 9422' ]]
phase=accounting
for job in 9409 9410 9421 9422; do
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
# The second archive contains the BMM comparison reader. The standalone
# residual comparison reader is supplied separately and pinned below.
tools=scripts/openbind/profiling
if [[ $action == check ]]; then
    reader=$(cat)
else
    [[ $action == submit ]]
    phase=staging
    folder=$(mktemp -d zip-eval-XXXXXXXX)
    files=("$tools"/{stack_kernel_quality,stack_receive_quality,receiver_pair,residual_pair,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack_kernel_quality.sbatch)
    (cd "$folder"
     tar xf - "${files[@]}"
     sha256sum "${files[@]}" > runner.sha256
     [[ $(sha256sum runner.sha256 | cut -d' ' -f1) == "$digest" ]])
    reader=$(< "$folder/$tools/residual_pair.py")
fi
phase=verification
# Check the same reader and rank entry points used for the worker export.
archive=$PWD/$second/baseline/src:$PWD/$first/candidate/src
printf '%s\n' "$reader" | sha256sum | grep -q '^5e1fc471c005e3920161014d3750ce9511291da8b911ec58364ccf1b6223f2ce '
printf '%s  %s\n' \
    5e4e0712b97410487103c68f4ff74bd7d2e1f69ae02e974e83181675c781dc14 "$second/baseline/src/$tools/receiver_pair.py" \
    38b910823e7430ae3557bcc1e4ebf5f5c56edee913d08122cb057a1e30d1a06a "$first/candidate/src/$tools/bmm_rank.py" \
    6ec71783afd70ceca5e606ac634a3b3af33db891e49c26fa8707d45d814e76e4 "$first/candidate/src/$tools/bmm_pack_fast.py" \
    bb00ba4e0cbd5e0704df12921b252ac2e97de859ca4f1033e329e4a42f03f6a1 "$second/baseline/src/$tools/residual_fast.py" |
    sha256sum --quiet -c -
read_pair() {
    if [[ $1 == 9409 ]]; then
        PYTHONPATH="$archive" python3 -B -S -X pycache_prefix=/dev/null -m scripts.openbind.profiling.receiver_pair "$1" "$2"
    else
        PYTHONPATH="$archive" python3 -B -S -X pycache_prefix=/dev/null - "$1" "$2" <<< "$reader"
    fi
}
verify_pair() (
    cd "$1"
    read_pair "$2" "$3" | python3 -I -B -S -c 'import hashlib,json,sys
from pathlib import Path
jobs = tuple(map(int,sys.argv[1:]))
bmm = jobs == (9409,9410)
roles=("stock","packed") if bmm else ("plain","fused")
keys=("candidate-stock","candidate-pack") if bmm else ("candidate-plain","candidate-fused")
entry="bmm_rank.py" if bmm else "residual_fast.py"
r=json.load(sys.stdin)
def pin(path):
    if not path.is_file() or path.resolve()!=path.absolute(): sys.exit(1)
    print(hashlib.sha256(path.read_bytes()).hexdigest(),path.absolute(),sep="  ")
if r["reference_job"] != 9310 or r["comparison"]["matched_samples"] != 1600: sys.exit(1)
pin(Path("plan.json"))
for i,(role,key,job) in enumerate(zip(roles,keys,jobs)):
    run=Path("candidate/runs")/f"compare-turbo-768-{job}"
    path=run/"checkpoints/last.ckpt"
    if r[role]["job"]!=job or not path.is_file() or path.resolve().parent!=path.parent.absolute(): sys.exit(1)
    if r[role]["coverage"]["rank_updates"] != 1600*i: sys.exit(1)
    attempt=Path((Path("candidate/plan")/key).read_text().splitlines()[-1])
    if (attempt/"job").read_text().count("exec python scripts/openbind/profiling/"+entry)!=1: sys.exit(1)
    if (attempt/"tools"/entry).read_bytes()!=(Path("candidate/src/scripts/openbind/profiling")/entry).read_bytes(): sys.exit(1)
    pin(run/"verified.json")
    pin(attempt/"job")
    pin(attempt/"tools"/entry)' "$2" "$3"
)
proof=$(verify_pair "$first" 9409 9410 && verify_pair "$second" 9421 9422)
[[ $(wc -l <<< "$proof") == 14 ]]
if [[ $action == check ]]; then
    echo 'Verified completed kernel jobs 9409/9410 and 9421/9422'
    exit 0
fi
cd "$folder"
printf '%s %s\n' "$first" "$second" > config
sha256sum config >> runner.sha256
printf '%s\n' "$proof" >> runner.sha256
ref=$STAGE/profiling/repeat-T5pUsjOY
sha256sum "$ref/plan.json" "$ref/candidate/runs/compare-turbo-768-9310/verified.json" \
    "$STAGE/runs/parent-cueq-384-8051/verified.json" "$STAGE/env/runtime-8399.sha256" >> runner.sha256
sha256sum --quiet -c runner.sha256
manifest=$(sha256sum runner.sha256 | cut -d' ' -f1)
for var in "${!SBATCH_@}"; do unset "$var"; done
phase=placement
idle_worker
phase=submit
printf '%s\n' "$folder"
sbatch --parsable -w "$worker" --chdir="$PWD" "$tools"/stack_kernel_quality.sbatch "$manifest" | tee id
REMOTE
)
bash -n -c "$remote"
printf '9409/9410 + 9421/9422, 1 H100, 20 evaluations, runner %s\n' "$digest"
if [[ $action == dry ]]; then exit 0; fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -B -S -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$2" "$3" "$4" "$action" "$digest")
if [[ $action == check ]]; then
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" < "$tools"/residual_pair.py
else
    tar cf - "${files[@]}" | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
fi
