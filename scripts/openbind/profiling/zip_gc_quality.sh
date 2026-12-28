#!/bin/bash
# bash zip_gc_quality.sh dry|check|submit repeat-XXXXXXXX worker-N [--clean]
# Default 9457/9458. --clean selects 9482/9483 or 9522/9523 by campaign.
set -euo pipefail
umask 077
[[ $# == 3 || ( $# == 4 && $4 == --clean ) ]] || exit 2
[[ $1 =~ ^(dry|check|submit)$ ]] || exit 2
[[ $2 =~ ^repeat-[a-zA-Z0-9]{8}$ ]] || exit 2
[[ $3 =~ ^worker-[0-9]+$ ]] || exit 2
order=9457/9458
if [[ $# == 4 ]]; then
    case $2 in
        repeat-39cRGPrs) order=9482/9483 ;;
        repeat-ZwMqyEmt) order=9522/9523 ;;
        *) exit 2 ;;
    esac
else
    [[ $2 != repeat-39cRGPrs && $2 != repeat-ZwMqyEmt ]] || exit 2
fi
action=$1
cd "$(dirname "$0")"
files=(zip_gc_quality.py zip_receive_quality.py zip_quality.py zip_results.py zip_gc_quality.sbatch)
bash -n zip_gc_quality.sbatch
python3 -I -B -S -c 'import ast,pathlib,sys
for p in sys.argv[1:]: ast.parse(pathlib.Path(p).read_bytes())' "${files[@]:0:4}"
digest=$(sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1)
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=preflight
exec 3>&2 2>/dev/null
trap 'if (( $? )); then echo "GC panel failed during $phase" >&3; fi' EXIT
cd "$1"
campaign=$2
worker=$3
action=$4
digest=$5
order=$6
case $order in
    9457/9458)
        [[ $campaign != repeat-39cRGPrs && $campaign != repeat-ZwMqyEmt ]]
        ledger=$'candidate clean-1 9457\ncandidate clean-2 9458'
        config=$campaign ;;
    9482/9483)
        [[ $campaign == repeat-39cRGPrs ]]
        ledger=$'candidate clean-2 9482\ncandidate clean-1 9483'
        config="$campaign --clean" ;;
    9522/9523)
        [[ $campaign == repeat-ZwMqyEmt ]]
        ledger=$'candidate clean-1 9522\ncandidate clean-2 9523'
        config="$campaign --clean" ;;
    *) exit 2 ;;
esac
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
[[ -d $campaign && -O $campaign && ! -L $campaign ]]
[[ $(< "$campaign/submission/ids") == "$ledger" ]]
phase=accounting
for job in "${order%/*}" "${order#*/}"; do
    [[ $(sacct -nX -j "$job" -o State,ExitCode -P) == 'COMPLETED|0:0' ]]
done
idle_worker() {
    sinfo -p main -hN -t idle -o '%N %G' |
        awk -v w="$worker" '$1==w && /h100.*:8/ {ok=1} END {exit !ok}'
}
phase=placement
idle_worker
phase=verification
(cd "$campaign/candidate/src"
 sha256sum --quiet -c - <<'PINS'
f0036bbbc4c7fe15d919603d9d59ec73bdac05f5d4a5164e1a5569a36121c5f4  ../preflight/core
0d4666fd54291ded1ec0ade479717becc2457213ac180c1f59dc000a8ba868d6  scripts/openbind/profiling/quality.py
6979c5d96d6437b758514d0d1089d786bbf67abbab6c39323530e560902d0c7b  docs/research/baseline.py
PINS
 if [[ $order != 9457/9458 ]]; then
     case $order in
         9482/9483) reader=a9352b9f890b09b4c1c09c25280db334b01da8bb1b206d052c93c7a3c85af67d ;;
         9522/9523) reader=f95df8ca5f55070bfbeff9e76839a4f6073f1edb57b3a6cd3fb5088b9637cd64 ;;
         *) exit 2 ;;
     esac
     printf '%s  scripts/openbind/profiling/zip_receive.py\n' "$reader" | sha256sum --quiet -c -
     echo '385ad5099a19ee527fc2f8ac5e3b7088796f0084abe8408102d57c0d44a43729  scripts/openbind/profiling/zip_gc_clean_rank.py' | sha256sum --quiet -c -
 else
     sha256sum --quiet -c - <<'TRACED'
5f9c6c60ece176f15a6a4ff0bbce3d71c9efbb41990eb0bd7004646f40743018  scripts/openbind/profiling/zip_receive.py
0ee76e2d3e6f2032391da5caf4f89d39f773b1d21937a0266b42453254a2716a  scripts/openbind/profiling/zip_gc_schedule.py
742fa7cff543b2c8375490c365477770932209e62ca2b88041b6fc0a665a2b44  scripts/openbind/profiling/zip_gc_rank.py
TRACED
 fi
 sha256sum --quiet -c ../preflight/core
 sha256sum --quiet -c ../preflight/helpers)
# Pin the plan and both verified receipts. Hash actual checkpoints on the worker.
proof=$(python3 -I -B -S -X pycache_prefix=/dev/null - "$campaign" "$order" <<'VERIFY'
import hashlib, json, sys
from pathlib import Path
root = Path.cwd()/sys.argv[1]
sys.path.insert(0, str(root/"candidate/src"))
from scripts.openbind.profiling import zip_receive
def pin(path):
    if not path.is_file() or path.resolve() != path: sys.exit(1)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path, sep="  ")
plan = json.loads((root/"plan.json").read_bytes())
clean = sys.argv[2] != "9457/9458"
jobs = {"9482/9483": (9483,9482), "9522/9523": (9522,9523), "9457/9458": (9457,9458)}[sys.argv[2]]
if clean:
    if not plan.get("gc_counts_sha256"): sys.exit(1)
    if jobs[0] > jobs[1]:
        if plan.get("receiver_first") is not True: sys.exit(1)
    elif "receiver_first" in plan: sys.exit(1)
elif not all(plan.get(k) for k in ("gc_schedule_sha256", "gc_rank_sha256")): sys.exit(1)
result = zip_receive.extract(root, *jobs)
if result["cpu_job"] != 9330 or result["comparison"]["matched_samples"] != 1600: sys.exit(1)
pin(root/"plan.json")
for slot,(role,job) in enumerate(zip(("control","scheduled"),jobs),1):
    run = root/"candidate"/"runs"/f"compare-cueq-384-{job}"
    path = run/"checkpoints/last.ckpt"
    if result[role]["job"] != job or not path.is_file() or path.resolve().parent != path.parent: sys.exit(1)
    pin(run/"verified.json")
    if clean:
        counts = result[role]["gen2"]
        if counts["explicit"] != (16 if slot==1 else 128) or counts["residual"] != 0: sys.exit(1)
        attempt,_ = zip_receive.graph.receipt(root,"candidate",f"clean-{slot}",str(job))
        for rank in range(8):
            pin(attempt/f"rank-{rank}/gc-counts.json")
VERIFY
)
lines=3
if [[ $order != 9457/9458 ]]; then lines=19; fi
[[ $(wc -l <<< "$proof") == "$lines" ]]
if [[ $action == check ]]; then
    echo "Verified completed GC jobs $order"
    exit 0
fi
[[ $action == submit ]]
phase=staging
folder=$(mktemp -d zip-eval-XXXXXXXX)
cd "$folder"
files=(zip_gc_quality.py zip_receive_quality.py zip_quality.py zip_results.py zip_gc_quality.sbatch)
tar xf - "${files[@]}"
sha256sum "${files[@]}" > runner.sha256
[[ $(sha256sum runner.sha256 | cut -d' ' -f1) == "$digest" ]]
printf '%s\n' "$config" > config
sha256sum config >> runner.sha256
printf '%s\n' "$proof" >> runner.sha256
sha256sum --quiet -c runner.sha256
manifest=$(sha256sum runner.sha256 | cut -d' ' -f1)
for var in "${!SBATCH_@}"; do unset "$var"; done
phase=placement
idle_worker
phase=submit
printf '%s\n' "$folder"
sbatch --parsable -w "$worker" --chdir="$PWD" zip_gc_quality.sbatch "$manifest" | tee id
REMOTE
)
bash -n -c "$remote"
printf '%s, 1 H100, 10 evaluations, runner %s\n' "$order" "$digest"
if [[ $action == dry ]]; then exit 0; fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -B -S -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$2" "$3" "$action" "$digest" "$order")
if [[ $action == check ]]; then
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" </dev/null
else
    tar cf - "${files[@]}" | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
fi
