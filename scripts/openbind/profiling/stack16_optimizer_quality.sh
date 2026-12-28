#!/bin/bash
# bash stack16_optimizer_quality.sh dry|check|submit repeat-XXXXXXXX worker-N COMPILED_JOB BATCHED_JOB
# Both 16-rank jobs used background delivery. Check is read-only.
set -euo pipefail
umask 077
[[ $# == 5 && $1 =~ ^(dry|check|submit)$ ]] || exit 2
[[ $2 =~ ^repeat-[a-zA-Z0-9]{8}$ ]] || exit 2
[[ $4 =~ ^[1-9][0-9]{0,8}$ && $5 =~ ^[1-9][0-9]{0,8}$ ]] || exit 2
(( 9622 < $4 && $4 < $5 )) || exit 2
[[ $3 =~ ^worker-[0-9]+$ ]] || exit 2
action=$1
cd "$(dirname "$0")/../../.."
tools=scripts/openbind/profiling
files=("$tools"/{stack16_optimizer_quality,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack16_optimizer_quality.sbatch)
bash -n "$tools"/stack16_optimizer_quality.sbatch
python3 -I -B -S -c 'import ast,pathlib,sys
for p in sys.argv[1:]: ast.parse(pathlib.Path(p).read_bytes())' "${files[@]:0:5}"
digest=$(sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1)
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=preflight
exec 3>&2 2>/dev/null
trap 'if (( $? )); then echo "Two-host optimizer panel failed during $phase" >&3; fi' EXIT
cd "$1"
campaign=$2
worker=$3
action=$4
digest=$5
compiled=$6
batched=$7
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
[[ $compiled =~ ^[1-9][0-9]{0,8}$ && $batched =~ ^[1-9][0-9]{0,8}$ ]]
(( 9622 < compiled && compiled < batched ))
[[ $(< "$campaign/submission/ids") == "baseline candidate-scale-compiled $compiled"$'\n'"candidate candidate-scale-batched $batched" ]]
phase=accounting
for job in 9622 "$compiled" "$batched"; do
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
ed9e2080df221e1a8d36184d70da53ef1593acf641d01d7976cda14c744a8c83  scripts/openbind/profiling/stack16.py
b2ca0f35955dd180baff1c4f46bc0e22e920e594baf1e1c7d120e79d762fdb71  scripts/openbind/profiling/stack16_delivery.py
ddf7621ccea7eb89958e54578615839d1bfca7f2f3b1a458d3542f4e6d74c965  scripts/openbind/profiling/stack16_delivery_rank.py
a011849bb73d7e793413cfa547257ef70bc623de36db458540bcdf8d6f4fffe5  scripts/openbind/profiling/queue_thread.py
cfb6bac959be42e93a8c2a6bae8e488269e9a46e40331264781a4be3100d5a1c  scripts/openbind/profiling/receive_rank.py
68f2d0b993cd359ed3a045b0ac9d7e31f2b3eb4214719fb4ed498daab671529d  scripts/openbind/profiling/hopper_tails.py
ae6f999c2069d5c9ccee4f82d1d10f57161258863bab7312381ffa00b44c6b05  scripts/openbind/profiling/stack16_optimizer.py
d9e451d2b58ea079dc34636b60b7a93a5354000658a5e240fcdfa54b818fbd9f  scripts/openbind/profiling/stack16_optimizer_smoke.py
d38babeb579485402f74c4d8a04f037de5b4aa538585a07ad40b5957acfa0854  scripts/openbind/profiling/stack16_optimizer_rank.py
ff60ddfba5c91a53a8efb90e405201a6de658f920d175976455917cc1661630c  scripts/openbind/profiling/launch.sh
PINS
     sha256sum --quiet -c ../preflight/core
     sha256sum --quiet -c ../preflight/helpers)
done
printf '%s  %s/run_pair.sh\n' 6d9114be270d77576b1c966c5092bc1895480a70b3d608c847d52afaeaa28460 "$campaign" | sha256sum --quiet -c -
# Read only the approved two-tree comparison. Hash checkpoint bytes on the worker.
proof=$(python3 -I -B -S -X pycache_prefix=/dev/null - "$campaign" "$compiled" "$batched" <<'VERIFY'
import hashlib, sys
from pathlib import Path
root = Path.cwd()/sys.argv[1]
sys.path.insert(0, str(root/"baseline/src"))
from scripts.openbind.profiling import stack16_optimizer as pair, compare_runs
def pin(path):
    if not path.is_file() or path.resolve()!=path: sys.exit(1)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path, sep="  ")
stage = root.parents[1]
smoke = "profiling/repeat-vHLscIJ6/candidate/runs/compare-turbo-768-9622"
jobs = tuple(map(int, sys.argv[2:]))
if pair.preflight(root, stage)["optimizer_smoke_reference"] != smoke: sys.exit(1)
result = pair.extract(root, *jobs)
if result["optimizer_smoke_job"] != 9622 or result["background_delivery"] is not True: sys.exit(1)
if result["comparison"]["matched_replay_ranks"] != 16: sys.exit(1)
if result["reference_job"] != 9368 or result["smoke_job"] != 9367: sys.exit(1)
if (result["updates"], result["timed_updates"]) != (200, 180): sys.exit(1)
if result["matched_samples"] != 3200 or result["compiled_calls_per_arm"] != 102400: sys.exit(1)
if result["matched_chunk_heights"] != 3200 or result["matched_prefix_heights"] != 80: sys.exit(1)
pin(root/"submission/ids")
pin(root/"run_pair.sh")
pin((stage/smoke).parents[2]/"plan.json")
pin(stage/smoke/"dispatch.json")
pin(root/"plan.json")
pin((stage/pair.delivery.SMOKE).parents[2]/"plan.json")
pin((stage/pair.delivery.CONTROL).parents[2]/"plan.json")
pin(stage/pair.delivery.CONTROL/"verified.json")
pin(stage/pair.rerun.GRAPH_REFERENCE/"verified.json")
pin(stage/pair.stack16.PARENT/"verified.json")
pin(stage/"env/runtime-8399.sha256")
for side in ("baseline", "candidate"):
    pin(root/side/"preflight/core")
    pin(root/side/"preflight/helpers")
for i, (role, job) in enumerate(zip(("compiled", "batched"), jobs, strict=True)):
    if result[role]["first_clip_calls"] != i: sys.exit(1)
    receiver = result[role]["receiver"]
    if receiver["warmup"]["deliveries"] != 320 or receiver["timed"]["deliveries"] != 2880: sys.exit(1)
    attempt = compare_runs.attempt(root, pair.SIDES[i], pair.KEYS[i])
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
[[ $(wc -l <<< "$proof") == 23 ]]
if [[ $action == check ]]; then
    echo "Verified completed two-host optimizer jobs $compiled/$batched"
    exit 0
fi
[[ $action == submit ]]
phase=staging
folder=$(mktemp -d zip-eval-XXXXXXXX)
cd "$folder"
tools=scripts/openbind/profiling
files=("$tools"/{stack16_optimizer_quality,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack16_optimizer_quality.sbatch)
tar xf - "${files[@]}"
sha256sum "${files[@]}" > runner.sha256
[[ $(sha256sum runner.sha256 | cut -d' ' -f1) == "$digest" ]]
printf '%s %s %s\n' "$campaign" "$compiled" "$batched" > config
sha256sum config >> runner.sha256
printf '%s\n' "$proof" >> runner.sha256
sha256sum --quiet -c runner.sha256
manifest=$(sha256sum runner.sha256 | cut -d' ' -f1)
for var in "${!SBATCH_@}"; do unset "$var"; done
phase=placement
idle_worker
phase=submit
printf '%s\n' "$folder"
sbatch --parsable -w "$worker" --chdir="$PWD" "$tools"/stack16_optimizer_quality.sbatch "$manifest" | tee id
REMOTE
)
bash -n -c "$remote"
printf '%s/%s, 1 H100, 10 evaluations, runner %s\n' "$4" "$5" "$digest"
if [[ $action == dry ]]; then exit 0; fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -B -S -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$2" "$3" "$action" "$digest" "$4" "$5")
if [[ $action == check ]]; then
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" </dev/null
else
    tar cf - "${files[@]}" | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
fi
