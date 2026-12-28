#!/bin/bash
# bash zip_suffix_quality.sh dry|check|submit repeat-XXXXXXXX repeat-YYYYYYYY worker-N
# bash zip_suffix_quality.sh dry|check|submit repeat-wcau5nXw worker-N --reverse
# bash zip_suffix_quality.sh dry|check|submit repeat-2hEDSt6P worker-N --scheduled
# bash zip_suffix_quality.sh dry|check|submit repeat-2mTT7rwC worker-N --scheduled-reverse
set -euo pipefail
umask 077
[[ $# == 4 && $1 =~ ^(dry|check|submit)$ ]] || exit 2
[[ $2 =~ ^repeat-[a-zA-Z0-9]{8}$ ]] || exit 2
action=$1
first=$2
if [[ $4 == --reverse ]]; then
    [[ $first == repeat-wcau5nXw && $3 =~ ^worker-[0-9]+$ ]] || exit 2
    second=$first worker=$3
    label='9486/9487, 1 H100, 10 evaluations'
elif [[ $4 == --scheduled ]]; then
    [[ $first == repeat-2hEDSt6P && $3 =~ ^worker-[0-9]+$ ]] || exit 2
    second=$first worker=$3
    label='9527/9528, 1 H100, 10 evaluations'
elif [[ $4 == --scheduled-reverse ]]; then
    [[ $first == repeat-2mTT7rwC && $3 =~ ^worker-[0-9]+$ ]] || exit 2
    second=$first worker=$3
    label='9569/9570, 1 H100, 10 evaluations'
else
    [[ $first != repeat-wcau5nXw && $3 != repeat-wcau5nXw && $3 != "$first" ]] || exit 2
    [[ $first != repeat-2hEDSt6P && $3 != repeat-2hEDSt6P ]] || exit 2
    [[ $first != repeat-2mTT7rwC && $3 != repeat-2mTT7rwC ]] || exit 2
    [[ $3 =~ ^repeat-[a-zA-Z0-9]{8}$ && $4 =~ ^worker-[0-9]+$ ]] || exit 2
    second=$3 worker=$4
    label='9418/9419 + 9455/9456, 1 H100, 20 evaluations'
fi
cd "$(dirname "$0")"
files=(zip_suffix_quality.py zip_index_quality.py zip_quality.py zip_results.py zip_suffix_quality.sbatch)
bash -n zip_suffix_quality.sbatch
python3 -I -B -S -c 'import ast,pathlib,sys
for p in sys.argv[1:]: ast.parse(pathlib.Path(p).read_bytes())' "${files[@]:0:4}"
digest=$(sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1)
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=preflight
exec 3>&2 2>/dev/null
trap 'if (( $? )); then echo "Suffix panel failed during $phase" >&3; fi' EXIT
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
limit=()
counts=0
if [[ $first == "$second" ]]; then
    campaigns=("$second")
    limit=(--time=00:39:00)
    if [[ $second == repeat-2hEDSt6P || $second == repeat-2mTT7rwC ]]; then
        reader=8380d80c14b6ea245e926db74438ae2743030fb370c8a15e400e57101d0a6629
        counts=16
        if [[ $second == repeat-2mTT7rwC ]]; then
            [[ $(< "$second/submission/ids") == $'candidate clean-1 9569\nbaseline clean-1 9570' ]]
            jobs=(9569 9570)
            config="$second --scheduled-reverse"
            description='9569/9570'
        else
            [[ $(< "$second/submission/ids") == $'baseline clean-1 9527\ncandidate clean-1 9528' ]]
            jobs=(9527 9528)
            config="$second --scheduled"
            description='9527/9528'
        fi
    else
        [[ $second == repeat-wcau5nXw ]]
        [[ $(< "$second/submission/ids") == $'candidate clean-1 9486\nbaseline clean-1 9487' ]]
        jobs=(9486 9487)
        config="$second --reverse"
        reader=3455e1fe21f30d8fdcfbe683f2896e4a60f5caca05a6ce63b68eb2e538e06217
        description='9486/9487'
    fi
else
    [[ $first != repeat-wcau5nXw && $second != repeat-wcau5nXw ]]
    [[ $first != repeat-2hEDSt6P && $second != repeat-2hEDSt6P ]]
    [[ $first != repeat-2mTT7rwC && $second != repeat-2mTT7rwC ]]
    [[ $(< "$first/submission/ids") == $'baseline clean-1 9418\ncandidate clean-1 9419' ]]
    [[ $(< "$second/submission/ids") == $'baseline clean-1 9455\ncandidate clean-1 9456' ]]
    campaigns=("$first" "$second")
    jobs=(9418 9419 9455 9456)
    config="$first $second"
    reader=b6f51f66b902a28d9fc198c18f78aa973de05b9b9b3fd37a224e7ad59bb546ca
    description='9418/9419 and 9455/9456'
fi
phase=accounting
for job in "${jobs[@]}"; do
    [[ $(sacct -nX -j "$job" -o State,ExitCode -P) == 'COMPLETED|0:0' ]]
done
idle_worker() {
    sinfo -p main -hN -t idle -o '%N %G' |
        awk -v w="$worker" '$1==w && /h100.*:8/ {ok=1} END {exit !ok}'
}
phase=placement
idle_worker
phase=verification
for campaign in "${campaigns[@]}"; do
    (cd "$campaign/baseline/src"
     sha256sum --quiet -c - <<'PANEL'
f0036bbbc4c7fe15d919603d9d59ec73bdac05f5d4a5164e1a5569a36121c5f4  ../preflight/core
0d4666fd54291ded1ec0ade479717becc2457213ac180c1f59dc000a8ba868d6  scripts/openbind/profiling/quality.py
6979c5d96d6437b758514d0d1089d786bbf67abbab6c39323530e560902d0c7b  docs/research/baseline.py
PANEL
     sha256sum --quiet -c ../preflight/core
     sha256sum --quiet -c ../preflight/helpers)
done
printf '%s  %s\n' "$reader" "$second/baseline/src/scripts/openbind/profiling/zip_suffix.py" |
    sha256sum --quiet -c -
# Bind each plan and verified checkpoint digest at submission.
# Read large checkpoint files only on the allocated worker.
proof=$(python3 -I -B -S -X pycache_prefix=/dev/null - "$first" "$second" <<'VERIFY'
import hashlib, sys
from pathlib import Path
first, second = [Path.cwd()/s for s in sys.argv[1:]]
sys.path.insert(0, str(second/"baseline/src"))
from scripts.openbind.profiling import zip_suffix
def pin(path):
    if not path.is_file() or path.resolve() != path: sys.exit(1)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path, sep="  ")
reverse = second.name in ("repeat-wcau5nXw", "repeat-2mTT7rwC")
scheduled = second.name in ("repeat-2hEDSt6P", "repeat-2mTT7rwC")
if first == second:
    jobs = {
        "repeat-wcau5nXw": (9487, 9486),
        "repeat-2hEDSt6P": (9527, 9528),
        "repeat-2mTT7rwC": (9570, 9569),
    }
    campaigns = ((second, jobs[second.name]),)
else:
    campaigns = ((first, (9418,9419)), (second, (9455,9456)))
for root, jobs in campaigns:
    result = zip_suffix.extract(root, *jobs)
    if result["cpu_job"] != 9330 or result["matched_samples"] != 1600: sys.exit(1)
    if result["suffix_smoke_job"] != 9034: sys.exit(1)
    if result.get("suffix_receiver_384", False) is not (root == second): sys.exit(1)
    if result.get("suffix_first", False) is not reverse: sys.exit(1)
    if result.get("suffix_gc", False) is not scheduled: sys.exit(1)
    pin(root/"plan.json")
    for role, job in zip(("baseline","candidate"), jobs):
        run = root/role/"runs"/f"compare-cueq-384-{job}"
        path = run/"checkpoints/last.ckpt"
        if result[role]["retained_blocks"] != (16 if role == "candidate" else 0): sys.exit(1)
        if root == second and result[role]["receiver"]["timed"]["deliveries"] != 1440: sys.exit(1)
        if result[role]["job"] != job or not path.is_file() or path.resolve().parent != path.parent: sys.exit(1)
        pin(run/"verified.json")
        if scheduled:
            counts = result[role]["gen2"]
            if not counts["total"] >= counts["explicit"] == 128 or counts["residual"] != 0: sys.exit(1)
            attempt, _ = zip_suffix.graph.receipt_paths(root, role, "clean-1", str(job))
            for rank in range(8):
                pin(attempt/f"rank-{rank}/gc-counts.json")
VERIFY
)
[[ $(wc -l <<< "$proof") == "$((3 * ${#campaigns[@]} + counts))" ]]
if [[ $action == check ]]; then
    echo "Verified completed suffix jobs $description"
    exit 0
fi
[[ $action == submit ]]
phase=staging
folder=$(mktemp -d zip-eval-XXXXXXXX)
cd "$folder"
files=(zip_suffix_quality.py zip_index_quality.py zip_quality.py zip_results.py zip_suffix_quality.sbatch)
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
sbatch --parsable -w "$worker" --chdir="$PWD" "${limit[@]}" zip_suffix_quality.sbatch "$manifest" | tee id
REMOTE
)
bash -n -c "$remote"
printf '%s, runner %s\n' "$label" "$digest"
if [[ $action == dry ]]; then exit 0; fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -B -S -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$first" "$second" "$worker" "$action" "$digest")
if [[ $action == check ]]; then
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" </dev/null
else
    tar cf - "${files[@]}" | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
fi
