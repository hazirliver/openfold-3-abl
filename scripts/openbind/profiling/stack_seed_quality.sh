#!/bin/bash
# bash stack_seed_quality.sh dry|check|submit repeat-XXXXXXXX worker-N ORIGINAL_JOB FUSED_JOB
# Both seed-43 jobs used background delivery. Check is read-only.
set -euo pipefail
umask 077
[[ $# == 5 && $1 =~ ^(dry|check|submit)$ ]] || exit 2
[[ $2 =~ ^repeat-[a-zA-Z0-9]{8}$ ]] || exit 2
[[ $4 =~ ^[1-9][0-9]{0,8}$ && $5 =~ ^[1-9][0-9]{0,8}$ ]] || exit 2
(( 9635 < $4 && $4 < $5 )) || exit 2
[[ $3 =~ ^worker-([0-9]|10)$ ]] || exit 2
action=$1
cd "$(dirname "$0")/../../.."
tools=scripts/openbind/profiling
files=("$tools"/{stack_seed_quality,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack_seed_quality.sbatch)
bash -n "$tools"/stack_seed_quality.sbatch
python3 -I -B -S -c 'import ast,pathlib,sys
for p in sys.argv[1:]: ast.parse(pathlib.Path(p).read_bytes())' "${files[@]:0:5}"
digest=$(sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1)
snapshot=$(sed -n 's/^SNAPSHOT = "\([^"]*\)"$/\1/p' "$tools/stack_seed_quality.py")
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=preflight
exec 3>&2 2>/dev/null
trap 'if (( $? )); then echo "Seed-43 quality panel failed during $phase" >&3; fi' EXIT
cd "$1"
campaign=$2
worker=$3
action=$4
digest=$5
original=$6
fused=$7
snapshot=$8
[[ $snapshot =~ ^[a-f0-9]{64}$ ]]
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
[[ $campaign =~ ^repeat-[a-zA-Z0-9]{8}$ && -d $campaign && -O $campaign && ! -L $campaign ]]
[[ $original =~ ^[1-9][0-9]{0,8}$ && $fused =~ ^[1-9][0-9]{0,8}$ ]]
(( 9635 < original && original < fused ))
[[ $(< "$campaign/submission/ids") == "candidate candidate-adds-original $original"$'\n'"candidate candidate-adds-fused $fused" ]]
phase=accounting
parent=$(python3 -I -BS -c 'import json,sys
p=json.load(open(sys.argv[1]))["parent_job"]
if type(p) is not int or not 9635 < p < int(sys.argv[2]): sys.exit(1)
print(p)' "$campaign/plan.json" "$original")
for job in 9634 9635 "$parent" "$original" "$fused"; do
    [[ $(sacct -nX -j "$job" -o State,ExitCode -P) == 'COMPLETED|0:0' ]]
done
idle_worker() {
    local pending list hosts
    sinfo -p main -hN -t idle -o '%N %G' |
        awk -v w="$worker" '$1==w && /h100.*:8/ {ok=1} END {exit !ok}'
    pending=$(squeue -ah -t PENDING -o '%n')
    while read -r list; do
        [[ $list == *worker* ]] || continue
        hosts=$(scontrol show hostnames "$list")
        if grep -Fxq "$worker" <<< "$hosts"; then return 1; fi
    done <<< "$pending"
}
phase=placement
idle_worker
phase=verification
(
    cd "$campaign"
    [[ $(sha256sum baseline/preflight/{core,helpers} candidate/preflight/{core,helpers} run_pair.sh candidate.patch | sha256sum | cut -d' ' -f1) == "$snapshot" ]]
    sha256sum --quiet -c - <<'PINS'
4d0522c20049facab515c8c5e4cb4f0be8bf25e0518e4e03cff6a964bd9be98a  baseline/preflight/core
43964b46b3040562d82a27e51bc206eaabfb16dbccedbc784f8365bdff389f71  candidate/preflight/core
fc5e0f55d989213be3952d316861bf0ea629ee31aea866fd20d460e8436182bb  candidate.patch
PINS
    for side in baseline candidate; do
        (cd "$side/src"
         sha256sum --quiet -c ../preflight/core
         sha256sum --quiet -c ../preflight/helpers)
    done
)
# Keep check read-only and defer checkpoint byte hashing to the worker.
proof=$(python3 -I -B -S -X pycache_prefix=/dev/null - "$campaign" "$original" "$fused" <<'VERIFY'
import hashlib, sys
from pathlib import Path
root = Path.cwd()/sys.argv[1]
stage = root.parents[1]
sys.path.insert(0, str(root/"baseline/src"))
from scripts.openbind.profiling import stack_seed_pair as pair, compare_runs, graph_depth as graph
def pin(path):
    if not path.is_file() or path.resolve()!=path: sys.exit(1)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path, sep="  ")
jobs = tuple(map(int, sys.argv[2:]))
plan = graph.read(root/"plan.json")
pair.validate_plan(plan)
graph.sources(root,plan)
parent = plan["parent_job"]
if type(parent) is not int or not 9635 < parent < jobs[0]: sys.exit(1)
result = pair.extract(root, *jobs)
for record in (plan, result):
    if (record["train_seed"],record["parent_job"],record["audit384_job"],record["audit_job"]) != (43,parent,9634,9635): sys.exit(1)
    if record["receiver_loop"] is not True or record["crop"] != 768: sys.exit(1)
if (result["reference_job"],result["dispatch_reference"],result["smoke_job"]) != (jobs[0],9310,9513): sys.exit(1)
if (result["world_size"], result["depth"], result["updates"], result["timed_updates"]) != (8,8,200,180): sys.exit(1)
counts = result["comparison"]
if (counts["matched_samples"],counts["matched_rank_heights"],counts["matched_replay_ranks"]) != (1600,1600,8): sys.exit(1)
if (counts["compiled_calls_per_run"],counts["graphs_per_rank"],counts["lr_updates"]) != (51200,1,200): sys.exit(1)
pin(root/"plan.json")
pin(root/"submission/ids")
pin(stage/f"runs/parent-cueq-384-{parent}/verified.json")
pin(stage/"env/runtime-8399.sha256")
pin(stage/"profiling/repeat-rXuW5CWZ/plan.json")
pin(stage/"profiling/repeat-T5pUsjOY/candidate/runs/compare-turbo-768-9310/dispatch.json")
for audit in (9634,9635):
    for rank in range(8):
        pin(stage/f"audit-{audit}/rank-{rank:05d}.jsonl")
for side in ("baseline","candidate"):
    pin(root/side/"preflight/core")
    pin(root/side/"preflight/helpers")
pin(root/"run_pair.sh")
pin(root/"candidate.patch")
for i, (role,job) in enumerate(zip(("original","fused"),jobs,strict=True)):
    arm = result[role]
    if arm["job"] != job or arm["first_clip_calls"] != 1 or arm["coverage"][role] != 76800: sys.exit(1)
    receiver = arm["receiver"]
    if receiver["warmup"]["deliveries"] != 160 or receiver["timed"]["deliveries"] != 1440: sys.exit(1)
    attempt = compare_runs.attempt(root, "candidate", pair.KEYS[i])
    run = compare_runs.run_path(attempt)
    path = run/"checkpoints/last.ckpt"
    if not path.is_file() or path.resolve().parent != path.parent: sys.exit(1)
    pin(run/"verified.json")
    pin(run/"summary.json")
    pin(run/"dispatch.json")
    pin(attempt/"job")
    pin(attempt/"tools"/pair.ENTRY)
VERIFY
)
[[ $(wc -l <<< "$proof") == 38 ]]
if [[ $action == check ]]; then
    echo "Verified completed seed-43 ordered addition jobs $original/$fused"
    exit 0
fi
[[ $action == submit ]]
phase=staging
folder=$(mktemp -d zip-eval-XXXXXXXX)
cd "$folder"
tools=scripts/openbind/profiling
files=("$tools"/{stack_seed_quality,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack_seed_quality.sbatch)
tar xf - "${files[@]}"
sha256sum "${files[@]}" > runner.sha256
[[ $(sha256sum runner.sha256 | cut -d' ' -f1) == "$digest" ]]
printf '%s %s %s\n' "$campaign" "$original" "$fused" > config
sha256sum config >> runner.sha256
printf '%s\n' "$proof" >> runner.sha256
sha256sum --quiet -c runner.sha256
manifest=$(sha256sum runner.sha256 | cut -d' ' -f1)
for var in "${!SBATCH_@}"; do unset "$var"; done
phase=placement
idle_worker
phase=submit
printf '%s\n' "$folder"
sbatch --parsable -w "$worker" --chdir="$PWD" "$tools"/stack_seed_quality.sbatch "$manifest" | tee id
REMOTE
)
bash -n -c "$remote"
printf '%s/%s, 1 H100, 10 evaluations, runner %s\n' "$4" "$5" "$digest"
if [[ $action == dry ]]; then
    if [[ ! $snapshot =~ ^[a-f0-9]{64}$ ]]; then echo "Timing source pin required before check or submit" >&2; fi
    exit 0
fi
[[ $snapshot =~ ^[a-f0-9]{64}$ ]] || exit 2
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -B -S -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$2" "$3" "$action" "$digest" "$4" "$5" "$snapshot")
if [[ $action == check ]]; then
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" </dev/null
else
    tar cf - "${files[@]}" | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
fi
