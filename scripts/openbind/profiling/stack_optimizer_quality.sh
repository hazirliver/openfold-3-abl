#!/bin/bash
# bash stack_optimizer_quality.sh dry|check|submit repeat-0RKtUDZe worker-N
# Compiled optimizer 9490 then batched optimizer 9491, both with delivery. Check is read-only.
set -euo pipefail
umask 077
[[ $# == 3 && $1 =~ ^(dry|check|submit)$ ]] || exit 2
[[ $2 == repeat-0RKtUDZe ]] || exit 2
[[ $3 =~ ^worker-[0-9]+$ ]] || exit 2
action=$1
cd "$(dirname "$0")/../../.."
tools=scripts/openbind/profiling
files=("$tools"/{stack_optimizer_quality,stack_receive_quality,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack_optimizer_quality.sbatch)
bash -n "$tools"/stack_optimizer_quality.sbatch
python3 -I -B -S -c 'import ast,pathlib,sys
for p in sys.argv[1:]: ast.parse(pathlib.Path(p).read_bytes())' "${files[@]:0:6}"
digest=$(sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1)
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=preflight
exec 3>&2 2>/dev/null
trap 'if (( $? )); then echo "Optimizer panel failed during $phase" >&3; fi' EXIT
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
[[ $campaign == repeat-0RKtUDZe && -d $campaign && -O $campaign && ! -L $campaign ]]
[[ $(< "$campaign/submission/ids") == $'baseline candidate-compiled 9490\ncandidate candidate-batched 9491' ]]
phase=accounting
for job in 9490 9491; do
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
         core=5f35067e12feffe1d8c22815502890ec3f8689eb3f919dd5c69f0945163bd925
     else
         core=43964b46b3040562d82a27e51bc206eaabfb16dbccedbc784f8365bdff389f71
     fi
     printf '%s  ../preflight/core\n' "$core" | sha256sum --quiet -c -
     sha256sum --quiet -c - <<'PINS'
0d4666fd54291ded1ec0ade479717becc2457213ac180c1f59dc000a8ba868d6  scripts/openbind/profiling/quality.py
6979c5d96d6437b758514d0d1089d786bbf67abbab6c39323530e560902d0c7b  docs/research/baseline.py
ca6e9fe2654cd410bb4e88a821a3739e4052559eef5b87b7afcc6f5249e273ca  scripts/openbind/profiling/stack_optimizer_pair.py
ce2435d8f0c43f21cd95a261ded53d29e7e1da8755f4b89ddedd6460caa8f73b  scripts/openbind/profiling/stack_optimizer_pair_rank.py
cbc7f8c480c0bfdc883dfbb21d130247fe3573194eac23e30efd53023a7c37c8  scripts/openbind/profiling/stack_index_pair.py
5e4e0712b97410487103c68f4ff74bd7d2e1f69ae02e974e83181675c781dc14  scripts/openbind/profiling/receiver_pair.py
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
from scripts.openbind.profiling import stack_optimizer_pair as pair, compare_runs
def pin(path):
    if not path.is_file() or path.resolve()!=path: sys.exit(1)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path, sep="  ")
result = pair.extract(root, 9490, 9491)
counts = result["comparison"]
if result["reference_job"] != 9310 or counts["matched_samples"] != 1600: sys.exit(1)
if counts["matched_rank_heights"] != 1600 or counts["matched_replay_ranks"] != 8: sys.exit(1)
pin(root/"plan.json")
for i,(role,job) in enumerate((("compiled",9490), ("batched",9491))):
    attempt = compare_runs.attempt(root, pair.SIDES[i], pair.KEYS[i])
    run = compare_runs.run_path(attempt)
    path = run/"checkpoints/last.ckpt"
    if not path.is_file() or path.resolve().parent != path.parent: sys.exit(1)
    if result[role]["job"] != job or result[role]["first_clip_calls"] != i: sys.exit(1)
    if result[role]["receiver"]["timed"]["deliveries"] != 1440: sys.exit(1)
    pin(run/"verified.json")
    pin(attempt/"job")
    pin(attempt/"tools"/pair.ENTRY)
VERIFY
)
[[ $(wc -l <<< "$proof") == 7 ]]
if [[ $action == check ]]; then
    echo 'Verified completed optimizer jobs 9490/9491'
    exit 0
fi
[[ $action == submit ]]
phase=staging
folder=$(mktemp -d zip-eval-XXXXXXXX)
cd "$folder"
tools=scripts/openbind/profiling
files=("$tools"/{stack_optimizer_quality,stack_receive_quality,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack_optimizer_quality.sbatch)
tar xf - "${files[@]}"
sha256sum "${files[@]}" > runner.sha256
[[ $(sha256sum runner.sha256 | cut -d' ' -f1) == "$digest" ]]
printf '%s\n' "$campaign" > config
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
sbatch --parsable -w "$worker" --chdir="$PWD" "$tools"/stack_optimizer_quality.sbatch "$manifest" | tee id
REMOTE
)
bash -n -c "$remote"
printf '9490/9491, 1 H100, 10 evaluations, runner %s\n' "$digest"
if [[ $action == dry ]]; then exit 0; fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -B -S -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$2" "$3" "$action" "$digest")
if [[ $action == check ]]; then
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" </dev/null
else
    tar cf - "${files[@]}" | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
fi
