#!/bin/bash
# bash zip16_quality.sh dry|check|submit repeat-XXXXXXXX worker-N [--decoder-first|--zip16-bounded]
# Check is read-only. Submit stages a private sibling.
set -euo pipefail
umask 077
[[ $# == 3 || ( $# == 4 && $4 =~ ^--(decoder-first|zip16-bounded)$ ) ]] || exit 2
[[ $1 =~ ^(dry|check|submit)$ ]] || exit 2
[[ $2 =~ ^repeat-[a-zA-Z0-9]{8}$ && $3 =~ ^worker-[0-9]+$ ]] || exit 2
action=$1
campaign=$2
worker=$3
order=9392/9393
if [[ ${4:-} == --decoder-first ]]; then order=9468/9469; fi
if [[ ${4:-} == --zip16-bounded ]]; then
    [[ $campaign == repeat-Vu3eMDlY ]] || exit 2
    order=9515/9516
else
    [[ $campaign != repeat-Vu3eMDlY ]] || exit 2
fi
cd "$(dirname "$0")"
files=(zip16_quality.py zip16_compare.py zip_quality.py zip_results.py zip16_quality.sbatch)
bash -n zip16_quality.sbatch
python3 -I -B -S -c 'import ast,pathlib,sys
for p in sys.argv[1:]: ast.parse(pathlib.Path(p).read_bytes())' "${files[@]:0:4}"
digest=$(sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1)
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=preflight
exec 3>&2 2>/dev/null
trap 'if (( $? )); then echo "ZIP panel failed during $phase" >&3; fi' EXIT
cd "$1"
campaign=$2
worker=$3
action=$4
digest=$5
order=$6
reader=(-)
case $order in
    9392/9393)
        control=9392 trial=9393
        ledger=$'baseline clean-1 9392\ncandidate clean-1 9393' ;;
    9468/9469)
        control=9469 trial=9468
        ledger=$'candidate clean-1 9468\nbaseline clean-1 9469' ;;
    9515/9516)
        [[ $campaign == repeat-Vu3eMDlY ]]
        control=9515 trial=9516
        reader=(-m scripts.openbind.profiling.zip16_receive)
        ledger=$'baseline clean-1 9515\ncandidate clean-1 9516' ;;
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
[[ -O $campaign && -d $campaign && ! -L $campaign ]]
[[ $(< "$campaign/submission/ids") == "$ledger" ]]
plan=$(sha256sum "$campaign/plan.json" | cut -d' ' -f1)
phase=accounting
for job in "$control" "$trial"; do
    [[ $(sacct -nX -j "$job" -o State,ExitCode -P) == 'COMPLETED|0:0' ]]
done
idle_worker() {
    sinfo -p main -hN -t idle -o '%N %G' |
        awk -v w="$worker" '$1==w && /h100.*:8/ {ok=1} END {exit !ok}'
}
phase=placement
idle_worker
phase=verification
verify_pair() (
    cd "$campaign/candidate/src"
    sha256sum --quiet -c ../preflight/core
    sha256sum --quiet -c ../preflight/helpers
    if [[ $order == 9515/9516 ]]; then
        echo 'd5c424ddb45e25c78f079cfc100de7e1ce3fc42f5996f6e722595a4008180888  scripts/openbind/profiling/zip16_receive.py' | sha256sum --quiet -c -
        echo '2584437815d81a64b3bbbb5c97ec0664732695c1f6e6823fc929225f6c67710f  scripts/openbind/profiling/zip16_compare.py' | sha256sum --quiet -c -
    fi
    cd ../..
    PYTHONPATH=candidate/src python3 -B -S -X pycache_prefix=/dev/null "${reader[@]}" "$control" "$trial" |
        python3 -I -B -S -c 'import json,sys
from pathlib import Path
r=json.load(sys.stdin)
jobs = tuple(map(int, sys.argv[1:]))
delivery = jobs == (9515, 9516)
if r.get("decoder_first",False) is not (jobs[0] > jobs[1]): sys.exit(1)
if r.get("zip16_bounded", False) is not delivery: sys.exit(1)
if delivery and (r["reference_job"] != 9392 or r["reference_jobs"] != [9392,9393]): sys.exit(1)
if (r["cpu_job"], r["matched_samples"]) != (9372, 3200): sys.exit(1)
roles = ("sync", "receive") if delivery else ("baseline", "candidate")
for side,role,job in zip(("baseline","candidate"),roles,jobs):
    d=Path(side)/"runs"/f"compare-cueq-384-{job}"/"checkpoints"
    p=d/"last.ckpt"
    if r[role]["job"] != job or not p.is_file() or p.resolve().parent != d.absolute(): sys.exit(1)' "$control" "$trial"
    printf '%s  plan.json\n' "$plan" | sha256sum --quiet -c -
)
if [[ $action == check ]]; then
    verify_pair
    printf 'Verified completed jobs %s and %s\n' "${order%/*}" "${order#*/}"
    exit 0
fi
[[ $action == submit ]]
phase=staging
folder=$(mktemp -d zip-eval-XXXXXXXX)
files=(zip16_quality.py zip16_compare.py zip_quality.py zip_results.py zip16_quality.sbatch)
tar xf - -C "$folder" "${files[@]}"
cd "$folder"
sha256sum "${files[@]}" > runner.sha256
[[ $(sha256sum runner.sha256 | cut -d' ' -f1) == "$digest" ]]
cd ..
phase=verification
verify_pair < "$folder/zip16_compare.py"
cd "$folder"
if [[ $order == 9515/9516 ]]; then
    printf '%s %s --zip16-bounded\n' "$campaign" "$plan" > config
else
    printf '%s %s\n' "$campaign" "$plan" > config
fi
sha256sum config >> runner.sha256
manifest=$(sha256sum runner.sha256 | cut -d' ' -f1)
for var in "${!SBATCH_@}"; do unset "$var"; done
phase=placement
idle_worker
phase=submit
printf '%s\n' "$folder"
sbatch --parsable -w "$worker" --chdir="$PWD" zip16_quality.sbatch "$manifest" | tee id
REMOTE
)
bash -n -c "$remote"
printf '%s, one H100, 10 evaluations, runner %s\n' "$order" "$digest"
if [[ $action == dry ]]; then exit 0; fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -B -S -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$campaign" "$worker" "$action" "$digest" "$order")
if [[ $action == check ]]; then
    input=zip16_compare.py
    if [[ $order == 9515/9516 ]]; then input=/dev/null; fi
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" < "$input"
else
    tar cf - "${files[@]}" | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
fi
