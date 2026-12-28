#!/bin/bash
# bash stack_softmax_quality.sh dry|check|submit repeat-XXXXXXXX worker-N ORIGINAL_JOB FUSED_JOB [--receiver-loop]
# Original uses ordered additions and native softmax. Fused uses strided softmax.
set -euo pipefail
umask 077
[[ ($# == 5 || $# == 6) && $1 =~ ^(dry|check|submit)$ ]] || exit 2
[[ $2 =~ ^repeat-[a-zA-Z0-9]{8}$ && $3 =~ ^worker-([0-9]|10)$ ]] || exit 2
[[ $4 =~ ^[1-9][0-9]{0,9}$ && $5 =~ ^[1-9][0-9]{0,9}$ ]] || exit 2
(( 9608 < $4 && $4 < $5 )) || exit 2
action=$1 campaign=$2 worker=$3 first=$4 last=$5 loop=0
if [[ $# == 6 ]]; then
    [[ $6 == --receiver-loop ]] || exit 2
    loop=1
fi
cd "$(dirname "$0")/../../.."
tools=scripts/openbind/profiling
files=("$tools"/{stack_softmax_quality,stack_receive_quality,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack_softmax_quality.sbatch)
bash -n "$tools"/stack_softmax_quality.sbatch
pins=$(python3 -IBS - "$loop" "${files[@]:0:6}" <<'PINS'
import ast,sys
from pathlib import Path
for path in sys.argv[2:]:
    ast.parse(Path(path).read_bytes())
sys.path.insert(0,str(Path.cwd()))
from scripts.openbind.profiling import stack_softmax_quality as driver
print(driver.helper_pins(sys.argv[1] == "1"))
PINS
)
digest=$({
    sha256sum "${files[@]}"
    printf '%s\n' "$pins" | sha256sum | sed 's/  -$/  pins.json/'
} | sha256sum | cut -d' ' -f1)
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=preflight
exec 3>&2 2>/dev/null
trap 'if (( $? )); then echo "Softmax panel failed during $phase" >&3; fi' EXIT
cd "$1"
campaign=$2 worker=$3 action=$4 digest=$5 first=$6 last=$7 loop=$8 pins=$9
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
[[ -O $campaign && -d $campaign && ! -L $campaign ]]
[[ $(< "$campaign/submission/ids") == "candidate candidate-adds-original $first"$'\n'"candidate candidate-adds-fused $last" ]]
phase=accounting
for job in "$first" "$last"; do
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
     elif [[ $loop == 1 ]]; then
         core=43964b46b3040562d82a27e51bc206eaabfb16dbccedbc784f8365bdff389f71
     else
         core=5f35067e12feffe1d8c22815502890ec3f8689eb3f919dd5c69f0945163bd925
     fi
     sha256sum --status -c - <<PINS
$core  ../preflight/core
0d4666fd54291ded1ec0ade479717becc2457213ac180c1f59dc000a8ba868d6  scripts/openbind/profiling/quality.py
6979c5d96d6437b758514d0d1089d786bbf67abbab6c39323530e560902d0c7b  docs/research/baseline.py
PINS
     sha256sum --status -c ../preflight/core
     sha256sum --status -c ../preflight/helpers)
done
# The staged reader verifies 9608, 9310 and all per-update launches.
# Bind receipt hashes here and read both checkpoint files on the worker.
proof=$(python3 -IBS -X pycache_prefix=/dev/null - "$campaign" "$first" "$last" "$loop" "$pins" <<'VERIFY'
import hashlib,json,sys
from pathlib import Path
root = Path.cwd()/sys.argv[1]
jobs = tuple(map(int,sys.argv[2:4]))
loop = sys.argv[4] == "1"
def digest(path):
    if not path.is_file() or path.resolve() != path: sys.exit(1)
    return hashlib.sha256(path.read_bytes()).hexdigest()
def pin(path):
    print(digest(path),path,sep="  ")
for side in ("baseline","candidate"):
    for name,sha in json.loads(sys.argv[5]).items():
        if digest(root/side/"src/scripts/openbind/profiling"/name) != sha: sys.exit(1)
    pin(root/side/"preflight/core")
    pin(root/side/"preflight/helpers")
sys.path.insert(0,str(root/"baseline/src"))
from scripts.openbind.profiling import stack_adds_pair as pair, compare_runs
result = pair.extract(root,*jobs)
if ("receiver_loop" in result) != loop or (loop and result["receiver_loop"] is not True): sys.exit(1)
if (result["original_mode"],result["fused_mode"]) != ("ordered","softmax"): sys.exit(1)
if (result["reference_job"],result["smoke_job"]) != (9310,9608): sys.exit(1)
counts = result["comparison"]
if counts["matched_samples"] != 1600 or counts["compiled_calls_per_run"] != 51200: sys.exit(1)
if counts["matched_rank_heights"] != 1600 or counts["matched_replay_ranks"] != 8: sys.exit(1)
stage = root.parents[1]
ref = stage/pair.rerun.PHASE_PROBE_REFERENCE
pin(root/"submission/ids")
pin(root/"plan.json")
pin(stage/pair.SMOKE/"plan.json")
pin(ref.parents[2]/"plan.json")
pin(ref/"verified.json")
pin(stage/"runs/parent-cueq-384-8051/verified.json")
pin(stage/"env/runtime-8399.sha256")
for i,(role,job) in enumerate(zip(("original","fused"),jobs)):
    attempt = compare_runs.attempt(root,"candidate",pair.KEYS[i])
    run = compare_runs.run_path(attempt)
    path = run/"checkpoints/last.ckpt"
    if not path.is_file() or path.resolve().parent != path.parent: sys.exit(1)
    arm = result[role]
    coverage = arm["coverage"]
    if arm["job"] != job or coverage[result[role+"_mode"]] != 76800: sys.exit(1)
    if (coverage["strided_launches"],coverage["backwards"]) != (76800*i,38400*i): sys.exit(1)
    if (arm["receiver"]["warmup"]["deliveries"], arm["receiver"]["timed"]["deliveries"]) != (160,1440): sys.exit(1)
    if arm.get("first_clip_calls",0) != int(loop): sys.exit(1)
    pin(attempt/"job")
    pin(attempt/"tools"/pair.ENTRY)
    for name in ("verified","dispatch","summary"):
        pin(run/(name+".json"))
    for rank in range(8):
        for name in ("resource-check","receiver","adds-counts"):
            pin(attempt/f"rank-{rank}"/(name+".json"))
VERIFY
)
[[ $(wc -l <<< "$proof") == 69 ]]
if [[ $action == check ]]; then
    echo "Verified completed incremental softmax jobs $first/$last"
    exit 0
fi
[[ $action == submit ]]
phase=staging
folder=$(mktemp -d zip-eval-XXXXXXXX)
cd "$folder"
tools=scripts/openbind/profiling
files=("$tools"/{stack_softmax_quality,stack_receive_quality,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack_softmax_quality.sbatch)
tar xf - "${files[@]}"
printf '%s\n' "$pins" > pins.json
sha256sum "${files[@]}" pins.json > runner.sha256
[[ $(sha256sum runner.sha256 | cut -d' ' -f1) == "$digest" ]]
printf '%s %s %s %s\n' "$campaign" "$first" "$last" "$loop" > config
sha256sum config >> runner.sha256
printf '%s\n' "$proof" >> runner.sha256
sha256sum --status -c runner.sha256
manifest=$(sha256sum runner.sha256 | cut -d' ' -f1)
for var in "${!SBATCH_@}"; do unset "$var"; done
phase=placement
idle_worker
phase=submit
printf '%s\n' "$folder"
sbatch --parsable -w "$worker" --chdir="$PWD" "$tools"/stack_softmax_quality.sbatch "$manifest" | tee id
REMOTE
)
bash -n -c "$remote"
printf '%s/%s native then strided softmax, receiver-loop %s, one H100, 10 evaluations, runner %s\n' "$first" "$last" "$loop" "$digest"
if [[ $action == dry ]]; then exit 0; fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -IBS -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$campaign" "$worker" "$action" "$digest" "$first" "$last" "$loop" "$pins")
login=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST")
if [[ $action == check ]]; then
    "${login[@]}" "$command" </dev/null
else
    tar cf - "${files[@]}" | "${login[@]}" "$command"
fi
