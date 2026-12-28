#!/bin/bash
# bash zip16_depth_quality.sh dry|check|submit repeat-XXXXXXXX worker-N D16_JOB D12_JOB
set -euo pipefail
umask 077
[[ $# == 5 && $1 =~ ^(dry|check|submit)$ ]] || exit 2
[[ $2 =~ ^repeat-[a-zA-Z0-9]{8}$ && $3 =~ ^worker-([0-9]|10)$ ]] || exit 2
[[ $2 != repeat-Vu3eMDlY && $2 != repeat-UBDFrLS0 ]] || exit 2
[[ $4 =~ ^[1-9][0-9]{0,9}$ && $5 =~ ^[1-9][0-9]{0,9}$ ]] || exit 2
(( 9548 < $4 && $4 < $5 )) || exit 2
action=$1 campaign=$2 worker=$3 first=$4 second=$5
cd "$(dirname "$0")"
files=(zip16_depth_quality.py zip_quality.py zip_results.py zip16_depth_quality.sbatch)
bash -n zip16_depth_quality.sbatch
python3 -I -B -S -c 'import ast,pathlib,sys
for p in sys.argv[1:]: ast.parse(pathlib.Path(p).read_bytes())' "${files[@]:0:3}"
digest=$(sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1)
reader=$(sed -n 's/^READER = "\([0-9a-f]\{64\}\)"$/\1/p' zip16_depth_quality.py)
[[ $reader =~ ^[0-9a-f]{64}$ && $(sha256sum zip16_depth.py | cut -d' ' -f1) == "$reader" ]]
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=preflight
exec 3>&2 2>/dev/null
trap 'if (( $? )); then echo "Depth panel failed during $phase" >&3; fi' EXIT
cd "$1"
campaign=$2 worker=$3 action=$4 digest=$5 reader=$6 first=$7 second=$8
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
[[ -O $campaign && -d $campaign && ! -L $campaign && ! -L $campaign/plan.json ]]
[[ $(< "$campaign/submission/ids") == "$(printf 'baseline clean-1 %s\ncandidate clean-1 %s' "$first" "$second")" ]]
phase=accounting
for job in "$first" "$second"; do
    [[ $(sacct -nX -j "$job" -o State,ExitCode -P) == 'COMPLETED|0:0' ]]
done
idle_worker() {
    sinfo -p main -hN -t idle -o '%N %G' |
        awk -v w="$worker" '$1==w && /h100.*:8/ {ok=1} END {exit !ok}'
}
phase=placement
idle_worker
phase=verification
cd "$campaign"
plan=$(sha256sum plan.json | cut -d' ' -f1)
for side in baseline candidate; do
    (
        cd "$side/src"
        sha256sum --quiet -c ../preflight/core
        sha256sum --quiet -c ../preflight/helpers
        printf '%s  scripts/openbind/profiling/zip16_depth.py\n' "$reader" | sha256sum --quiet -c -
    )
done
config=$(
    PYTHONPATH=candidate/src python3 -BS -X pycache_prefix=/dev/null -m scripts.openbind.profiling.zip16_depth "$first" "$second" |
        python3 -I -BS -c 'import json,re,sys
from pathlib import Path
r=json.load(sys.stdin)
name,a,b,plan=sys.argv[1:]
if (r["crop"], r["world_size"], r["matched_samples"], r["depth_order"]) != (384,16,3200,[16,12]): sys.exit(1)
if (r["reference_job"], r["cpu_job"], r["decoder_cpu_job"]) != (9516,9548,9372): sys.exit(1)
hashes=[]
for side,depth,job in (("baseline",16,a),("candidate",12,b)):
    run=Path(side)/"runs"/f"compare-cueq-384-{job}"
    ckpt=run/"checkpoints/last.ckpt"
    sha=json.loads((run/"verified.json").read_bytes())["sha256"]
    if r[f"depth{depth}"]["job"] != int(job) or not re.fullmatch("[a-f0-9]{64}",sha): sys.exit(1)
    if not ckpt.is_file() or ckpt.resolve().parent != ckpt.parent.absolute(): sys.exit(1)
    hashes.append(sha)
print(name,a,b,plan,*hashes)' "$campaign" "$first" "$second" "$plan"
)
printf '%s  plan.json\n' "$plan" | sha256sum --quiet -c -
cd ..
if [[ $action == check ]]; then
    printf 'Verified depth jobs %s and %s\n' "$first" "$second"
    exit 0
fi
[[ $action == submit ]]
phase=staging
folder=$(mktemp -d zip-eval-XXXXXXXX)
files=(zip16_depth_quality.py zip_quality.py zip_results.py zip16_depth_quality.sbatch)
tar xf - -C "$folder" "${files[@]}"
cd "$folder"
sha256sum "${files[@]}" > runner.sha256
[[ $(sha256sum runner.sha256 | cut -d' ' -f1) == "$digest" ]]
printf '%s\n' "$config" > config
sha256sum config >> runner.sha256
manifest=$(sha256sum runner.sha256 | cut -d' ' -f1)
for var in "${!SBATCH_@}"; do unset "$var"; done
phase=placement
idle_worker
phase=submit
printf '%s\n' "$folder"
sbatch --parsable -w "$worker" --chdir="$PWD" zip16_depth_quality.sbatch "$manifest" | tee id
REMOTE
)
bash -n -c "$remote"
printf '%s/%s, one H100, 10 evaluations, runner %s\n' "$first" "$second" "$digest"
if [[ $action == dry ]]; then exit 0; fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -BS -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$campaign" "$worker" "$action" "$digest" "$reader" "$first" "$second")
login=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST")
if [[ $action == check ]]; then
    "${login[@]}" "$command" </dev/null
else
    tar cf - "${files[@]}" | "${login[@]}" "$command"
fi
