#!/bin/bash
# Verify the seed-43 CPU audits before a single, bounded parent continuation.
set -euo pipefail
umask 077
[[ $# == 2 || ( $# == 1 && ${1:-} == audits ) ]] || exit 2
action=$1
case $action in
    audits) [[ $# == 1 ]] || exit 2 ;;
    dry|check|submit) [[ $2 =~ ^worker-([0-9]|10)$ ]] || exit 2 ;;
    export) [[ $2 =~ ^[1-9][0-9]{3,}$ && $2 -gt 9635 ]] || exit 2 ;;
    *) exit 2 ;;
esac
tools=$(cd "$(dirname "$0")" && pwd)
reader=$tools/stack_seed_audit.py
manifest=ac18ac6085cc5907fb0e1ae4986d3cfb8cc355185cfc1d873cab16c5a8a74f5a
if [[ $action == dry ]];then
    scratch=$(mktemp -d)
    trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$scratch"' EXIT
    digest=$(python3 -BS "$tools/stack_seed_stage.py" "$scratch")
    [[ $manifest == "$digest" ]]
    bash -n "$scratch/parent.sbatch"
    (cd "$scratch"; PYTHONPATH=src python3 -BS -c 'import sys;exec(compile(sys.stdin.read(),"reader","exec"),{"__name__":"reader"})' < "$reader")
    echo "Seed 43, 9634/9635, one 8-H100 cuEq parent, 384 tokens, 200 updates, 60 minutes"
    exit
fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ ]]
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
export STAGE="$1"
root="$STAGE/profiling/seed-sou8c36i"
cd "$root"
test -O .
test "$PWD" = "$(pwd -P)"
test "$(sha256sum manifest.sha256|cut -d' ' -f1)" = "$4"
sha256sum --quiet -c manifest.sha256
account() {
    sacct -nXP -j "$1" -o JobID,State,ExitCode,AllocCPUS,AllocNodes,TimelimitRaw,ReqMem,AllocTRES
}
[[ $(cat 384.id) == 9634 && $(cat 768.id) == 9635 ]]
for id in 9634 9635;do
    info=$(account "$id")
    [[ $info == "$id|COMPLETED|0:0|32|1|75|256G|"* && $info != *gpu* ]]
done
parent=()
if [[ $2 == export ]];then
    [[ $(cat parent.id) == "$3" ]]
    info=$(account "$3")
    [[ $info == "$3|COMPLETED|0:0|64|1|60|512G|"* && $info =~ [\|,]gres/gpu=8(,|$) ]]
    parent=("$3")
fi
receipt=$(cd "$STAGE"; PYTHONPATH="$root/src" python3 -BS - 9634 9635 "${parent[@]}")
if [[ $2 == audits ]];then echo "$receipt";exit;fi
if [[ $2 == export ]]; then
    python3 -BS -c '
import json,sys
old=json.load(open("audits.json"))
new=json.loads(sys.argv[1])
added={"parent_job","matched_parent_samples","replay_ranks","checkpoint_sha256","parent_recycles_sha256"}
if old != {k:v for k,v in new.items() if k not in added} or old.get("seed")!=43:
    sys.exit("Parent evidence differs from initial CPU checks")
' "$receipt"
    echo "$receipt"
    exit
fi
[[ ! -e parent.id && ! -e submission.lock ]]
sinfo -p main -N -h -t idle -o '%N %T %G' |grep -E "^$3 idle gpu:nvidia_h100_80gb_hbm3:8(\\(|$)" >/dev/null
pending=$(squeue -ah -t PENDING -o '%n')
while read -r list; do
    [[ $list == *worker* ]] || continue
    hosts=$(scontrol show hostnames "$list")
    if grep -Fxq "$3" <<< "$hosts"; then exit 1; fi
done <<< "$pending"
if [[ $2 == check ]];then echo "$receipt";exit;fi
mkdir submission.lock
( set -C; echo "$receipt" > audits.json )
sbatch --parsable -N1 -n8 --ntasks-per-node=8 -c8 --mem=512G -w "$3" \
    -p main --gres=gpu:nvidia_h100_80gb_hbm3:8 --time=01:00:00 \
    -J of3-43-parent -o 'parent-%j.log' parent.sbatch parent cueq 384 |tee parent.id
REMOTE
)
command=$(python3 -c 'import shlex,sys;print(shlex.join(sys.argv[1:]))' bash -c "$remote" bash "$OF3_STAGE" "$action" "${2:-}" "$manifest")
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" < "$reader"
