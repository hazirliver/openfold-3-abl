#!/bin/bash
# bash zip_reuse_quality.sh dry|check|submit repeat-XXXXXXXX worker-N CONTROL_JOB TRIAL_JOB
set -euo pipefail
umask 077
[[ $# == 5 && $1 =~ ^(dry|check|submit)$ ]] || exit 2
[[ $2 =~ ^repeat-[a-zA-Z0-9]{8}$ && $3 =~ ^worker-([0-9]|10)$ ]] || exit 2
[[ $4 =~ ^[1-9][0-9]{0,9}$ && $5 =~ ^[1-9][0-9]{0,9}$ ]] || exit 2
(( 9604 < $4 && 9604 < $5 && $4 != $5 )) || exit 2
action=$1 campaign=$2 worker=$3 first=$4 second=$5
cd "$(dirname "$0")"
files=(zip_reuse_quality.py zip_quality.py zip_results.py zip_reuse_quality.sbatch)
bash -n zip_reuse_quality.sbatch
python3 -I -B -S -c 'import ast,pathlib,sys
for p in sys.argv[1:]: ast.parse(pathlib.Path(p).read_bytes())' "${files[@]:0:3}"
digest=$(sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1)
reader=$(sed -n 's/^READER = "\([0-9a-f]\{64\}\)"$/\1/p' zip_reuse_quality.py)
overlay=$(sed -n 's/^OVERLAY = "\([0-9a-f]\{64\}\)"$/\1/p' zip_reuse_quality.py)
[[ $reader =~ ^[0-9a-f]{64}$ && $overlay =~ ^[0-9a-f]{64}$ ]]
sha256sum --quiet -c - <<PINS
$overlay  zip_reuse_pair.py
4e1ce7704af9b3c5aba26e6900e43a2d6e467e9c4b1339193762ebcf9cfb972c  zip_quality.py
4d81ea8a1c92b60a662cb84b583ac282158775a1e4889405a0aab093b5c18b38  zip_results.py
PINS
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=preflight
exec 3>&2 2>/dev/null
trap 'if (( $? )); then echo "Reuse panel failed during $phase" >&3; fi' EXIT
cd "$1"
campaign=$2 worker=$3 action=$4 digest=$5 reader=$6 overlay=$7 first=$8 second=$9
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
if (( first < second )); then
    order=$(printf 'baseline clean-1 %s\ncandidate clean-1 %s' "$first" "$second")
else
    order=$(printf 'candidate clean-1 %s\nbaseline clean-1 %s' "$second" "$first")
fi
[[ ! -L $campaign/submission/ids && $(< "$campaign/submission/ids") == "$order" ]]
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
        if [[ $side == baseline ]]; then
            core=f0036bbbc4c7fe15d919603d9d59ec73bdac05f5d4a5164e1a5569a36121c5f4
        else
            core=16977ecc46079397fa0455499ccd725638c604571d254d989225739b11662884
        fi
        sha256sum --status -c - <<PINS
$core  ../preflight/core
$reader  scripts/openbind/profiling/zip_suffix.py
$overlay  scripts/openbind/profiling/zip_reuse_pair.py
0d4666fd54291ded1ec0ade479717becc2457213ac180c1f59dc000a8ba868d6  scripts/openbind/profiling/quality.py
6979c5d96d6437b758514d0d1089d786bbf67abbab6c39323530e560902d0c7b  docs/research/baseline.py
PINS
        sha256sum --status -c ../preflight/core
        sha256sum --status -c ../preflight/helpers
    )
done
# Read checkpoint bytes on the allocated worker. Bind their verified digests
# plus the original count, delivery and resource receipts before submission.
evidence=$(python3 -IBS -X pycache_prefix=/dev/null - "$first" "$second" <<'VERIFY'
import hashlib,json,sys
from pathlib import Path
root=Path.cwd()
sys.path.insert(0,str(root/"baseline/src"))
from scripts.openbind.profiling import zip_suffix
jobs=tuple(map(int,sys.argv[1:]))
r=zip_suffix.extract(root,*jobs)
if (r["cpu_job"], r["matched_samples"], r["reuse_smoke_job"]) != (9330,1600,9604): sys.exit(1)
if r.get("reuse_first",False) is not (jobs[1] < jobs[0]): sys.exit(1)
if r["reuse_gc"] is not True or r["reuse_receiver_384"] is not True: sys.exit(1)
def pin(path):
    if not path.is_file() or path.resolve()!=path: sys.exit(1)
    content=path.read_bytes()
    print(hashlib.sha256(content).hexdigest(),path,sep="  ")
    return content
hashes=[]
for i,(side,job) in enumerate(zip(("baseline","candidate"), jobs)):
    arm=r[side]
    if (arm["job"],arm["retained_blocks"],arm["preparations"]) != (job,0,1600*i): sys.exit(1)
    attempt,run=zip_suffix.graph.receipt_paths(root,side,"clean-1",str(job))
    ckpt=run/"checkpoints/last.ckpt"
    if not ckpt.is_file() or ckpt.resolve().parent != ckpt.parent: sys.exit(1)
    sha=json.loads(pin(run/"verified.json"))["sha256"]
    if not zip_suffix.graph.digest(sha): sys.exit(1)
    hashes.append(sha)
    for rank in range(8):
        for key in ("receiver","resource-check","gc-counts","reuse-counts"):
            pin(attempt/f"rank-{rank}/{key}.json")
print(*hashes)
VERIFY
)
proof=${evidence%$'\n'*}
[[ $(wc -l <<< "$proof") == 66 ]]
config="$campaign $first $second $plan ${evidence##*$'\n'}"
printf '%s  plan.json\n' "$plan" | sha256sum --status -c -
cd ..
if [[ $action == check ]]; then
    printf 'Verified control %s and reuse %s\n' "$first" "$second"
    exit 0
fi
[[ $action == submit ]]
phase=staging
folder=$(mktemp -d zip-eval-XXXXXXXX)
files=(zip_reuse_quality.py zip_quality.py zip_results.py zip_reuse_quality.sbatch)
tar xf - -C "$folder" "${files[@]}"
cd "$folder"
sha256sum "${files[@]}" > runner.sha256
[[ $(sha256sum runner.sha256 | cut -d' ' -f1) == "$digest" ]]
printf '%s\n' "$config" > config
sha256sum config >> runner.sha256
printf '%s\n' "$proof" >> runner.sha256
sha256sum --status -c runner.sha256
manifest=$(sha256sum runner.sha256 | cut -d' ' -f1)
for var in "${!SBATCH_@}"; do unset "$var"; done
phase=placement
idle_worker
phase=submit
printf '%s\n' "$folder"
sbatch --parsable -w "$worker" --chdir="$PWD" zip_reuse_quality.sbatch "$manifest" | tee id
REMOTE
)
bash -n -c "$remote"
printf '%s/%s, one H100, 10 evaluations, runner %s\n' "$first" "$second" "$digest"
if [[ $action == dry ]]; then exit 0; fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -BS -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$campaign" "$worker" "$action" "$digest" "$reader" "$overlay" "$first" "$second")
login=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST")
if [[ $action == check ]]; then
    "${login[@]}" "$command" </dev/null
else
    tar cf - "${files[@]}" | "${login[@]}" "$command"
fi
