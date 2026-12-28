#!/bin/bash
# Compare the 9588/9589 methods under the independent eight-rank seed-43 parent.
set -euo pipefail
umask 077
[[ $# == 2 || $# == 3 ]] || exit 2
[[ $1 =~ ^(dry|check|submit)$ && $2 =~ ^worker-([0-9]|10)$ ]] || exit 2
[[ $1 == dry || ( $# == 3 && -s $3 ) ]] || exit 2
action=$1
worker=$2
tools=$(cd "$(dirname "$0")" && pwd)
receipt=
if [[ $# == 3 ]]; then receipt=$(realpath "$3"); fi
cd "$tools/../../.."
scratch=$(mktemp -d)
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$scratch"' EXIT
python3 -BS - "$scratch" "$receipt" <<'PY'
import sys
from pathlib import Path
from scripts.openbind.profiling import stack_seed_pair_prepare as prep
from scripts.openbind.profiling import stack_seed_pair as reader
from scripts.openbind.profiling import stack_seed_quality as quality
root = Path(sys.argv[1])
if sys.argv[2]:
    row=reader.audit._load(Path(sys.argv[2]))
    required=dict(seed=43, ranks=8, audit384=9634, audit768=9635, epochs=2,
                  samples_per_epoch=1600, matched_across_crops=3200,
                  matched_seed_bridge=1600, matched_parent_samples=1600,
                  replay_ranks=8)
    reader.require(all(row.get(k)==v and type(row[k]) is int for k,v in required.items())
                   and all(reader.graph.digest(row.get(k+"_sha256")) for k in
                           ("audit384","audit768","ordered_draws","heights","recycles",
                            "parent_recycles","prefix_heights","checkpoint")),
                   "Incomplete pilot verification")
    parent, digest = row["parent_job"],reader.audit._hash(row,canonical=True)
else:
    parent, digest = 9700,"f"*64
plan = prep.build(root,parent,digest)
reader.stage(root,plan)
reader.require(quality.snapshot(root)==quality.SNAPSHOT, "Changed private seed-43 sources")
PY
read -r parent digest snap < <(python3 -BS - "$scratch" <<'PY'
import sys,json
from pathlib import Path
from scripts.openbind.profiling.stack_seed_quality import SNAPSHOT
p=json.loads((Path(sys.argv[1])/"plan.json").read_bytes())
print(p["parent_job"], p["seed_receipt_sha256"], SNAPSHOT)
PY
)
if [[ $action == dry ]];then
    (cd "$scratch" && bash run_pair.sh dry)
    exit
fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
# Read the original input export again before allowing either timing job.
bash "$tools/stack_seed_parent.sh" export "$parent" |
    python3 -BS -c 'from scripts.openbind.profiling.stack_seed_audit import _hash, _unique
import json,sys
if _hash(json.load(sys.stdin,object_pairs_hook=_unique),canonical=True)!=sys.argv[1]:
    sys.exit("Parent differs from the approved pilot")' "$digest"
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=inputs
exec 3>&2 2>/dev/null
trap 'if (( $? )); then echo "Seed-43 comparison failed during $phase" >&3; fi' EXIT
cd "$1"
[[ -O pilot.env && ! -L pilot.env ]]
set -a
source ./pilot.env >/dev/null
set +a
test "$STAGE" = "$PWD"
export PARENT="parent-cueq-384-$4" AUDIT_384=audit-9634 AUDIT_768=audit-9635
export RUNTIME=8399 OF3_PROBE_REFERENCE=profiling/repeat-T5pUsjOY/candidate/runs/compare-turbo-768-9310
[[ $(< profiling/seed-sou8c36i/parent.id) == "$4" ]]
test -s "runs/$PARENT/checkpoints/last.ckpt"
test -s "$OF3_PROBE_REFERENCE/dispatch.json"
test -s env/runtime-8399.tar
for rank in {00000..00007}; do
    test -s "$AUDIT_768/rank-$rank.jsonl"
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
if [[ $2 == check ]];then echo "Verified seed-43 parent $4 and idle worker";exit;fi
phase=staging
root=$(mktemp -d "$STAGE/profiling/repeat-XXXXXXXX")
cd "$root"
echo "${root##*/}"
tar xzf -
[[ $(sha256sum plan.json | cut -d' ' -f1) == "$5" ]]
[[ $(sha256sum baseline/preflight/{core,helpers} candidate/preflight/{core,helpers} run_pair.sh candidate.patch |sha256sum|cut -d' ' -f1) == "$6" ]]
for side in baseline candidate; do
    (cd "$side/src";sha256sum --quiet -c ../preflight/core;sha256sum --quiet -c ../preflight/helpers)
done
export PYTHONDONTWRITEBYTECODE=1
for var in "${!SBATCH_@}"; do unset "$var"; done
phase=verification
PYTHONPATH=candidate/src python3 -BS -c 'from pathlib import Path
from scripts.openbind.profiling import stack_seed_pair as s
root=Path.cwd()
s.preflight(root,root.parents[1])'
phase=placement
check_worker "$3"
phase=submission
bash run_pair.sh submit "$3" |awk '/^candidate candidate-adds-(original|fused) [0-9]+$/ {print;fflush()}'
test "$(wc -l < submission/ids)" -eq 2
REMOTE
)
bash -n -c "$remote"
plan=$(sha256sum "$scratch/plan.json"|cut -d' ' -f1)
cmd=$(python3 -IBS -c 'import shlex,sys;print(shlex.join(sys.argv[1:]))' bash -c "$remote" bash "$OF3_STAGE" "$action" "$worker" "$parent" "$plan" "$snap")
if [[ $action == check ]];then
    ssh -n -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$cmd"
else
    tar czf - -C "$scratch" . | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$cmd"
fi
