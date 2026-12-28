#!/bin/bash
# bash zip_freeze_quality.sh dry|check|submit repeat-XXXXXXXX worker-N
set -euo pipefail
umask 077
[[ $# == 3 && $1 =~ ^(dry|check|submit)$ ]] || exit 2
[[ $3 =~ ^worker-[0-9]+$ ]] || exit 2
case $2 in
    repeat-GiGVCReJ) order=9609/9610 ;;
    repeat-eWy9Ooxl) order=9649/9650 ;;
    *) exit 2 ;;
esac
action=$1
cd "$(dirname "$0")"
files=(zip_freeze_quality.py zip_gc_quality.py zip_receive_quality.py zip_quality.py zip_results.py zip_freeze_quality.sbatch)
bash -n zip_freeze_quality.sbatch
python3 -I -B -S -c 'import ast,pathlib,sys
for p in sys.argv[1:]: ast.parse(pathlib.Path(p).read_bytes())' "${files[@]:0:5}"
digest=$(sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1)
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=preflight
exec 3>&2 2>/dev/null
trap 'if (( $? )); then echo "Freeze panel failed during $phase" >&3; fi' EXIT
cd "$1"
campaign=$2
worker=$3
action=$4
digest=$5
case $campaign in
    repeat-GiGVCReJ)
        control=9609 frozen=9610
        ledger=$'candidate clean-1 9609\ncandidate clean-2 9610' ;;
    repeat-eWy9Ooxl)
        control=9650 frozen=9649
        ledger=$'candidate clean-2 9649\ncandidate clean-1 9650' ;;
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
[[ ! -L $campaign/submission/ids ]]
[[ $(< "$campaign/submission/ids") == "$ledger" ]]
phase=accounting
for job in "$control" "$frozen"; do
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
b75fc0b7a0af5619d5da9e2d98db9d059c8c40833c3093469c7014b22c6bbbab  scripts/openbind/profiling/zip_receive.py
58cab47f5865406061c75663660dbd29709dbe26a3d9e2c951b21435e44e0bd0  scripts/openbind/profiling/zip_gc_clean_rank.py
20e2520dd02cbf41bfd1c0da86ef0054f06c3d352d01e3a083350cfdb79fc84b  scripts/openbind/profiling/zip_freeze_rank.py
07a9ba874717e2806fc1fa2e7035d15db09820f0db1504c8d3ed5c7ae45f15c5  scripts/openbind/profiling/zip_freeze_pair.py
PINS
 sha256sum --quiet -c ../preflight/core
 sha256sum --quiet -c ../preflight/helpers)
# Keep checkpoint hashing on the evaluation worker. Bind every collection
# boundary and both verified endpoints before the evaluation is submitted.
proof=$(python3 -I -B -S -X pycache_prefix=/dev/null - "$campaign" "$control" "$frozen" <<'VERIFY'
import hashlib,sys
from pathlib import Path
root=Path.cwd()/sys.argv[1]
sys.path.insert(0,str(root/"candidate/src"))
from scripts.openbind.profiling import zip_receive
def pin(path):
    if not path.is_file() or path.resolve()!=path: sys.exit(1)
    print(hashlib.sha256(path.read_bytes()).hexdigest(),path,sep="  ")
control,frozen=map(int,sys.argv[2:])
result=zip_receive.extract(root,control,frozen)
if result["gc_freeze_384"] is not True or result["cpu_job"]!=9330 or result["comparison"]["matched_samples"]!=1600: sys.exit(1)
pin(root/"plan.json")
pin(root/"submission/ids")
for slot,(role,job) in enumerate((("control",control),("scheduled",frozen)),1):
    attempt,run=zip_receive.graph.receipt(root,"candidate",f"clean-{slot}",str(job))
    checkpoint=run/"checkpoints/last.ckpt"
    if result[role]["job"]!=job or not checkpoint.is_file() or checkpoint.resolve().parent!=checkpoint.parent: sys.exit(1)
    counts=result[role]["gen2"]
    if counts["explicit"]!=128 or counts["residual"]!=0: sys.exit(1)
    pin(run/"verified.json")
    for rank in range(8):
        for name in ("gc-counts.json","freeze-counts.json"):
            pin(attempt/f"rank-{rank}"/name)
VERIFY
)
[[ $(wc -l <<< "$proof") == 36 ]]
if [[ $action == check ]]; then
    echo "Verified completed freeze jobs $control/$frozen"
    exit 0
fi
[[ $action == submit ]]
phase=staging
folder=$(mktemp -d zip-eval-XXXXXXXX)
cd "$folder"
files=(zip_freeze_quality.py zip_gc_quality.py zip_receive_quality.py zip_quality.py zip_results.py zip_freeze_quality.sbatch)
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
sbatch --parsable -w "$worker" --chdir="$PWD" zip_freeze_quality.sbatch "$manifest" | tee id
REMOTE
)
bash -n -c "$remote"
printf '%s, 1 H100, 10 evaluations, runner %s\n' "$order" "$digest"
if [[ $action == dry ]]; then exit 0; fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -B -S -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$2" "$3" "$action" "$digest")
if [[ $action == check ]]; then
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" </dev/null
else
    tar cf - "${files[@]}" | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
fi
