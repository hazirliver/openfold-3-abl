#!/bin/bash
# bash zip_receive_quality.sh dry|check|submit repeat-XXXXXXXX repeat-YYYYYYYY worker-N
# First campaign 9360/9361, second campaign 9411/9412. Check is read-only.
set -euo pipefail
umask 077
[[ $# == 4 && $1 =~ ^(dry|check|submit)$ ]] || exit 2
[[ $2 =~ ^repeat-[a-zA-Z0-9]{8}$ && $3 =~ ^repeat-[a-zA-Z0-9]{8}$ ]] || exit 2
[[ $2 != "$3" && $4 =~ ^worker-[0-9]+$ ]] || exit 2
action=$1
cd "$(dirname "$0")"
files=(zip_receive_quality.py zip_quality.py zip_results.py zip_receive_quality.sbatch)
bash -n zip_receive_quality.sbatch
python3 -I -B -S -c 'import ast,pathlib,sys
for p in sys.argv[1:]: ast.parse(pathlib.Path(p).read_bytes())' "${files[@]:0:3}"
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
[[ $(< "$first/submission/ids") == $'candidate clean-1 9360\ncandidate clean-2 9361' ]]
[[ $(< "$second/submission/ids") == $'candidate clean-2 9411\ncandidate clean-1 9412' ]]
phase=accounting
for job in 9360 9361 9411 9412; do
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
    (cd "$campaign/candidate/src"
     sha256sum --quiet -c ../preflight/core
     sha256sum --quiet -c ../preflight/helpers)
done
# Bind both plans and all four verified checkpoint digests at submission.
# Read large checkpoint files only on the allocated worker.
proof=$(python3 -I -B -S -X pycache_prefix=/dev/null - "$first" "$second" <<'VERIFY'
import hashlib, sys
from pathlib import Path
first, second = [Path.cwd()/s for s in sys.argv[1:]]
sys.path.insert(0, str(second/"candidate/src"))
from scripts.openbind.profiling import zip_receive
def pin(path):
    if not path.is_file() or path.resolve() != path: sys.exit(1)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path, sep="  ")
for root, jobs in ((first, (9360,9361)), (second, (9412,9411))):
    result = zip_receive.extract(root, *jobs)
    if result["cpu_job"] != 9330 or result["comparison"]["matched_samples"] != 1600: sys.exit(1)
    pin(root/"plan.json")
    for role, job in zip(("sync","receive"), jobs):
        run = root/"candidate"/"runs"/f"compare-cueq-384-{job}"
        path = run/"checkpoints/last.ckpt"
        if result[role]["job"] != job or not path.is_file() or path.resolve().parent != path.parent: sys.exit(1)
        pin(run/"verified.json")
VERIFY
)
[[ $(wc -l <<< "$proof") == 6 ]]
if [[ $action == check ]]; then
    echo 'Verified completed receiver jobs 9360/9361 and 9411/9412'
    exit 0
fi
[[ $action == submit ]]
phase=staging
folder=$(mktemp -d zip-eval-XXXXXXXX)
cd "$folder"
files=(zip_receive_quality.py zip_quality.py zip_results.py zip_receive_quality.sbatch)
tar xf - "${files[@]}"
sha256sum "${files[@]}" > runner.sha256
[[ $(sha256sum runner.sha256 | cut -d' ' -f1) == "$digest" ]]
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
sbatch --parsable -w "$worker" --chdir="$PWD" zip_receive_quality.sbatch "$manifest" | tee id
REMOTE
)
bash -n -c "$remote"
printf '9360/9361 + 9411/9412, 1 H100, 20 evaluations, runner %s\n' "$digest"
if [[ $action == dry ]]; then exit 0; fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -B -S -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$2" "$3" "$4" "$action" "$digest")
if [[ $action == check ]]; then
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" </dev/null
else
    tar cf - "${files[@]}" | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
fi
