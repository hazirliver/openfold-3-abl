#!/bin/bash
# bash stack_head_quality.sh dry|check|submit repeat-SW3UlWB1 worker-N
# Original 9543 then direct 9544 with background delivery in both arms. Check is read-only.
set -euo pipefail
umask 077
[[ $# == 3 && $1 =~ ^(dry|check|submit)$ ]] || exit 2
[[ $2 == repeat-SW3UlWB1 ]] || exit 2
[[ $3 =~ ^worker-[0-9]+$ ]] || exit 2
action=$1
cd "$(dirname "$0")/../../.."
tools=scripts/openbind/profiling
files=("$tools"/{stack_head_quality,stack_receive_quality,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack_head_quality.sbatch)
bash -n "$tools"/stack_head_quality.sbatch
python3 -I -B -S -c 'import ast,pathlib,sys
for p in sys.argv[1:]: ast.parse(pathlib.Path(p).read_bytes())' "${files[@]:0:6}"
digest=$(sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1)
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=preflight
exec 3>&2 2>/dev/null
trap 'if (( $? )); then echo "Head projection panel failed during $phase" >&3; fi' EXIT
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
[[ $campaign == repeat-SW3UlWB1 && -d $campaign && -O $campaign && ! -L $campaign ]]
[[ $(< "$campaign/submission/ids") == $'candidate candidate-head-original 9543\ncandidate candidate-head-direct 9544' ]]
phase=accounting
for job in 9543 9544; do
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
dd2e1780549a1c948458f716a07608351398ac94bac219917d6a9fe078abbaac  scripts/openbind/profiling/stack_head_pair.py
1deadc2e65460f785545891b80e2bd93d78875fb5475a2f902706b6889854c99  scripts/openbind/profiling/stack_head_pair_rank.py
348fbdb4a58cfab7e2a779499c95350b5490f721ecfabb05f259f29eb71c10b1  scripts/openbind/profiling/head_projection.py
77f6d7dc0b79ebfd4641358cf0ff79b4d8a9e36152755562127b23a26a36bacc  scripts/openbind/profiling/head_eligibility.py
dd92dddbf366b582962642acce5f442119b26c02173a437b02224fb2d79f24b0  scripts/openbind/profiling/verify_head_joint.py
b617508b440cfcfc758daf317c30ddeb7f8cf58dd5ef714573f2504f794ec725  scripts/openbind/profiling/queue_thread.py
08cf241d1fe1fbb061afddf60c99ac39268a2755d571defe0d85b4ee903ebc3f  scripts/openbind/profiling/receive_rank.py
cbc7f8c480c0bfdc883dfbb21d130247fe3573194eac23e30efd53023a7c37c8  scripts/openbind/profiling/stack_index_pair.py
e40f4515e6a4070c57dc11165a8abea3d330bbff7fd983cfef0ffff3618e96e6  scripts/openbind/profiling/receiver_pair.py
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
from scripts.openbind.profiling import stack_head_pair as pair, compare_runs
def pin(path):
    if not path.is_file() or path.resolve()!=path: sys.exit(1)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path, sep="  ")
result = pair.extract(root, 9543, 9544)
counts = result["comparison"]
if result["reference_job"] != 9310 or result["smoke_job"] != 9530: sys.exit(1)
if (result["updates"], result["timed_updates"]) != (200, 180): sys.exit(1)
if counts["matched_samples"] != 1600 or counts["compiled_calls_per_run"] != 51200: sys.exit(1)
if counts["matched_rank_heights"] != 1600 or counts["matched_replay_ranks"] != 8: sys.exit(1)
pin(root/"plan.json")
pin(root.parents[1]/pair.SMOKE/"plan.json")
for side in ("baseline", "candidate"):
    pin(root/side/"preflight/core")
    pin(root/side/"preflight/helpers")
for i,(role,job) in enumerate((("original",9543), ("direct",9544))):
    attempt = compare_runs.attempt(root, "candidate", pair.KEYS[i])
    run = compare_runs.run_path(attempt)
    path = run/"checkpoints/last.ckpt"
    if not path.is_file() or path.resolve().parent != path.parent: sys.exit(1)
    if result[role]["job"] != job or result[role]["coverage"][role] != 571584: sys.exit(1)
    if result[role]["receiver"]["warmup"]["deliveries"] != 160: sys.exit(1)
    if result[role]["receiver"]["timed"]["deliveries"] != 1440: sys.exit(1)
    pin(run/"verified.json")
    pin(run/"summary.json")
    pin(attempt/"job")
    pin(attempt/"tools"/pair.ENTRY)
VERIFY
)
[[ $(wc -l <<< "$proof") == 14 ]]
if [[ $action == check ]]; then
    echo 'Verified completed head projection jobs 9543/9544'
    exit 0
fi
[[ $action == submit ]]
phase=staging
folder=$(mktemp -d zip-eval-XXXXXXXX)
cd "$folder"
tools=scripts/openbind/profiling
files=("$tools"/{stack_head_quality,stack_receive_quality,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack_head_quality.sbatch)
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
sbatch --parsable -w "$worker" --chdir="$PWD" "$tools"/stack_head_quality.sbatch "$manifest" | tee id
REMOTE
)
bash -n -c "$remote"
printf '9543/9544, 1 H100, 10 evaluations, runner %s\n' "$digest"
if [[ $action == dry ]]; then exit 0; fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -B -S -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$2" "$3" "$action" "$digest")
if [[ $action == check ]]; then
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" </dev/null
else
    tar cf - "${files[@]}" | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
fi
