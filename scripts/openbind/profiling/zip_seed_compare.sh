#!/bin/bash
# Two 384-token continuations from the same independent seed and replay.
set -euo pipefail
umask 077
[[ $# == 2 && $1 =~ ^(dry|check|submit)$ && $2 =~ ^worker-([0-9]|10)$ ]] || exit 2
action=$1
worker=$2
tools=$(cd "$(dirname "$0")" && pwd)
cd "$tools/../../.."
scratch=$(mktemp -d)
trap 'python3 -c "import shutil,sys;shutil.rmtree(sys.argv[1])" "$scratch"' EXIT
mkdir "$scratch/pair"
python3 -BS - "$scratch" <<'PY'
import os, shutil, sys
from pathlib import Path
from scripts.openbind.profiling import zip_seed_freeze as prep
tmp = Path(sys.argv[1])
root = tmp / "pair"
plan = prep.build(root)
prep.require(
    plan["train_seed"] == 43 and plan["parent_job"] == 9662
    and plan["audit_job"] == 9634 and plan["nodes"] == 1 and plan["per_node"] == 8
    and plan["gc_freeze_384"] is True
    and plan["jobs"] == [["candidate",key,"off"] for key in ("clean-1","clean-2")],
    "Unexpected seed-43 freeze plan",
)
(tmp / "pins").write_text(" ".join((
    prep.rerun.sha(root / "plan.json"),
    plan["seed_receipt_sha256"], plan["zip_parity_sha256"],
)) + "\n")
shutil.copytree(root, tmp / "check", copy_function=os.link)
PY
read -r plan parent cpu < "$scratch/pins"
snap=$(cd "$scratch/pair" && sha256sum baseline/preflight/{core,helpers} candidate/preflight/{core,helpers} run_pair.sh |sha256sum|cut -d' ' -f1)
(
    cd "$scratch/check"
    bash run_pair.sh dry > "$scratch/log"
    printf 'candidate clean-1 100\ncandidate clean-2 101\n' |cmp - submission/ids
    [[ $(wc -l < submission/commands) == 2 ]]
    [[ $(grep -c -- '-t 00:45:00 ' submission/commands) == 2 ]]
    [[ $(grep -c -- 'gpu:nvidia_h100_80gb_hbm3:8' submission/commands) == 2 ]]
    grep -Fq -- '--dependency=afterok:100 --kill-on-invalid-dep=yes' <<< "$(tail -1 submission/commands)"
)
echo 'Verified two dependent 8-H100 jobs, each capped at 45 minutes'
[[ $action != dry ]] || exit 0
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
bash "$tools/stack_seed_parent.sh" export 9662 |
    python3 -BS -c 'import json,sys
from scripts.openbind.profiling.stack_seed_audit import _hash, _unique
if _hash(json.load(sys.stdin,object_pairs_hook=_unique),canonical=True)!=sys.argv[1]:
    sys.exit("Changed parent or ordered input receipt")' "$parent"

remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=inputs
exec 3>&2 2>/dev/null
trap 'if (( $? )); then echo "Seed-43 freeze comparison failed during $phase" >&3; fi' EXIT
cd "$1"
[[ -O pilot.env && ! -L pilot.env && ! -L profiling ]]
set -a
# shellcheck source=/dev/null
source ./pilot.env >/dev/null
set +a
[[ $STAGE == "$PWD" && $STAGE == "$(pwd -P)" ]]
export PARENT=parent-cueq-384-9662 AUDIT_384=audit-9634 RUNTIME=8399
[[ -s env/runtime-8399.tar && -s runs/$PARENT/checkpoints/last.ckpt ]]
[[ $(sacct -nXP -j 9676 -o State,ExitCode,AllocNodes,TimelimitRaw) == 'COMPLETED|0:0|1|60' ]]
for rank in {00000..00007}; do
    test -s "$AUDIT_384/rank-$rank.jsonl"
    test -s "runs/$PARENT/replay/epoch-00001/rank-$rank.pt"
done
check_worker() {
    local pending list hosts
    sinfo -p main -N -h -t idle -o '%N %T %G' |grep -E "^$1 idle gpu:nvidia_h100_80gb_hbm3:8(\\(|$)" >/dev/null
    pending=$(squeue -ah -t PENDING -o '%n')
    while read -r list; do
        [[ $list == *worker* ]] || continue
        hosts=$(scontrol show hostnames "$list")
        if grep -Fxq "$1" <<< "$hosts";then return 1;fi
    done <<< "$pending"
}
phase=placement
check_worker "$3"
if [[ $2 == check ]]; then echo "Verified 9662, 9676 and idle placement"; exit; fi
phase=staging
root=$(mktemp -d "$STAGE/profiling/repeat-XXXXXXXX")
cd "$root"
echo "${root##*/}"
tar xzf -
[[ $(sha256sum plan.json | cut -d' ' -f1) == "$4" ]]
[[ $(sha256sum baseline/preflight/{core,helpers} candidate/preflight/{core,helpers} run_pair.sh |sha256sum|cut -d' ' -f1) == "$5" ]]
for side in baseline candidate; do
    (cd "$side/src";sha256sum --quiet -c ../preflight/core;sha256sum --quiet -c ../preflight/helpers)
done
for var in "${!SBATCH_@}"; do unset "$var"; done
phase=verification
PYTHONPATH=candidate/src python3 -BS -c 'from pathlib import Path
from scripts.openbind.profiling import zip_receive
import sys
plan,_=zip_receive._stage(Path.cwd())
if plan["zip_parity_sha256"]!=sys.argv[1] or plan["seed_receipt_sha256"]!=sys.argv[2]:
    sys.exit("Unexpected CPU checks")' "$6" "$7"
phase=placement
check_worker "$3"
phase=submission
bash run_pair.sh submit "$3" |awk '/^candidate clean-[12] [0-9]+$/ {print;fflush()}'
test "$(wc -l < submission/ids)" -eq 2
REMOTE
)
bash -n -c "$remote"
cmd=$(python3 -IBS -c 'import shlex,sys;print(shlex.join(sys.argv[1:]))' bash -c "$remote" bash "$OF3_STAGE" "$action" "$worker" "$plan" "$snap" "$cpu" "$parent")
if [[ $action == check ]]; then
    ssh -n -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$cmd"
else
    tar czf - -C "$scratch/pair" . |ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$cmd"
fi
