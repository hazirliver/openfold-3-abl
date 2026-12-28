#!/bin/bash
# Seed 43. Both audits are CPU only. The GPU parent is submitted separately.
set -euo pipefail
umask 077
[[ $# == 3 && $1 =~ ^(dry|check|submit)$ && $2 != "$3" ]] || exit 2
for node in "$2" "$3"; do [[ $node =~ ^worker-([0-9]|10)$ ]] || exit 2; done
tools=$(cd "$(dirname "$0")" && pwd)
scratch=$(mktemp -d)
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$scratch"' EXIT
digest=$(python3 -BS "$tools/stack_seed_stage.py" "$scratch")
[[ $digest == ac18ac6085cc5907fb0e1ae4986d3cfb8cc355185cfc1d873cab16c5a8a74f5a ]]
(cd "$scratch"; sha256sum --quiet -c manifest.sha256; bash -n audit.sbatch; bash -n parent.sbatch)
echo "Training seed 43, crops 384 and 768, 8 CPU ranks each, 75 minutes each, $digest"
[[ $1 != dry ]] || exit 0
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ ]]
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
export STAGE="$1"
cd "$STAGE"
test -O pilot.env
test -s pilot.verified
test -s pilot/train_pdb_subset.yaml
test -s env/runtime-8399.tar
test -s env/runtime-8399.sha256
test -s runs/parent-cueq-384-8051/verified.json
for audit in audit-8047 audit-8050;do
    for rank in {00000..00007}; do test -s "$audit/rank-$rank.jsonl";done
done
check_worker() {
    local pending list hosts
    sinfo -p main -hN -t idle -o '%N %T' |grep -Fx "$1 idle" >/dev/null
    pending=$(squeue -ah -t PENDING -o '%n')
    while read -r list; do
        [[ $list == *worker* ]] || continue
        hosts=$(scontrol show hostnames "$list")
        if grep -Fxq "$1" <<< "$hosts"; then return 1; fi
    done <<< "$pending"
}
check_worker "$3"
check_worker "$4"
echo 'Inputs present and both workers idle'
[[ $2 == submit ]] || exit 0
d=$(mktemp -d "$STAGE/profiling/seed-XXXXXXXX")
cd "$d"
echo "${d##*/}"
tar xzf -
test "$(sha256sum manifest.sha256 |cut -d ' ' -f1)" = "$5"
sha256sum --quiet -c manifest.sha256
unset SBATCH_GRES SBATCH_GPUS SBATCH_GPUS_PER_NODE SBATCH_GPUS_PER_SOCKET SBATCH_GPUS_PER_TASK
for crop in 384 768;do
    if [[ $crop == 384 ]];then node=$3;else node=$4;fi
    check_worker "$node"
    sbatch --parsable -N1 -n8 --ntasks-per-node=8 -c4 --mem=256G -w "$node" \
        -p main --time=01:15:00 -J "of3-cpu43-$crop" -o "audit-$crop-%j.log" audit.sbatch "$crop" \
        |tee "$crop.id"
done
REMOTE
)
command=$(python3 -c 'import shlex,sys;print(shlex.join(sys.argv[1:]))' bash -c "$remote" bash "$OF3_STAGE" "$1" "$2" "$3" "$digest")
if [[ $1 == submit ]]; then
    tar czf - -C "$scratch" . | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
else
    ssh -n -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
fi
