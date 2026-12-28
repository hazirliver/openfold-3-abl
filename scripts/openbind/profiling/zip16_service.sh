#!/bin/bash
# bash scripts/openbind/profiling/zip16_service.sh dry|check|submit worker-N
# Use OF3_HOST and OF3_STAGE for check and submit. Check never uploads files.
set -euo pipefail
umask 077
[[ $# == 2 && $1 =~ ^(dry|check|submit)$ && $2 =~ ^worker-([0-9]|10)$ ]] || exit 2
action=$1 worker=$2
tools_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
source "$tools_dir/lead_cpu.sh"
cd "$tools_dir/../../.."
root=$(mktemp -d)
trap 'python3 -BS -c "import shutil,sys;shutil.rmtree(sys.argv[1])" "$root"' EXIT
lead_cpu_stage "$root" --overlap >/dev/null
digest=$(python3 -BS "$tools_dir/zip16_service.py" stage "$root")
[[ $digest =~ ^[a-f0-9]{64}$ ]]
(
    cd "$root"
    printf '%s  sha256sums\n' "$digest" | sha256sum --quiet --strict -c -
    sha256sum --quiet --strict -c sha256sums
    grep -Eq '^[a-f0-9]{64}  lead_cpu.sbatch$' sha256sums
    bash -n lead_cpu.sbatch
    for side in baseline candidate; do
        (cd "snapshot/$side/src" && sha256sum --quiet -c ../preflight/core ../preflight/helpers)
    done
)

remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=preflight
exec 3>&1 >/dev/null 2>&1
trap 'if (( $? )); then echo "CPU service check failed during $phase" >&3; fi' EXIT
cd "$1"
[[ -O pilot.env && ! -L pilot.env && -d profiling && ! -L profiling ]]
set -a
# shellcheck source=/dev/null
source ./pilot.env
set +a
[[ $STAGE == "$PWD" && $STAGE == "$1" ]]
action=$2 worker=$3 digest=$4
export RUNTIME=8399 PARENT=parent-native-384-8433 AUDIT_384=audit-8431
sha256sum --quiet --strict -c pilot.verified
test -s "env/runtime-$RUNTIME.tar"
test -s "env/runtime-$RUNTIME.sha256"
cmp "env/runtime-$RUNTIME.sha256" "runs/$PARENT/runtime-$RUNTIME.sha256"
test -s "runs/$PARENT/verified.json"
for rank in {00000..00015}; do
    test -s "$AUDIT_384/rank-$rank.jsonl"
    test -s "runs/$PARENT/replay/epoch-00001/rank-$rank.pt"
done
phase=accounting
reference=profiling/repeat-1qKyfuzZ
[[ ! -L $reference && ! -L $reference/submission/ids ]]
printf 'baseline clean-1 9602\ncandidate clean-1 9603\n' | cmp - "$reference/submission/ids"
for job in 9602 9603; do
    info=$(sacct -nX -j "$job" -o State,ExitCode -P)
    [[ $info == 'COMPLETED|0:0' ]]
done
idle_worker() {
    local pending list hosts
    sinfo -p main -N -h -t idle -o '%N %T' | grep -Fx "$worker idle"
    pending=$(squeue -ah -t PENDING -o '%n')
    while read -r list; do
        [[ $list == *worker* ]] || continue
        hosts=$(scontrol show hostnames "$list")
        [[ -n $hosts ]]
        if grep -Fxq "$worker" <<< "$hosts"; then exit 1; fi
    done <<< "$pending"
}
phase=placement
idle_worker
if [[ $action == check ]]; then
    echo "Verified jobs 9602 and 9603 and idle placement" >&3
    exit 0
fi
[[ $action == submit ]]
phase=staging
directory=$(mktemp -d "$STAGE/profiling/lead-XXXXXXXX")
cd "$directory"
tar xzf -
printf '%s  sha256sums\n' "$digest" | sha256sum --quiet --strict -c -
sha256sum --quiet --strict -c sha256sums
export PAIR_ROOT="$directory/snapshot"
for var in "${!SBATCH_@}"; do unset "$var"; done
phase=placement
idle_worker
phase=submission
echo "${directory##*/}" >&3
id=$(sbatch --parsable -p main -w "$worker" -N1 -n16 --ntasks-per-node=16 -c4 \
    --mem=512G --time=01:00:00 -J of3-lead-cpu lead_cpu.sbatch)
[[ $id =~ ^[1-9][0-9]*$ ]]
printf '%s\n' "$id" | tee id >&3
REMOTE
)
bash -n -c "$remote"
printf '16 CPU ranks x 4 cores, 512 GiB, 60 minutes, 0 GPUs, manifest %s\n' "$digest"
[[ $action != dry ]] || exit 0
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -BS -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$action" "$worker" "$digest")
service_login() {
    # Only the remote script's sanitized responses should be published.
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" 2>/dev/null
}
if [[ $action == check ]]; then
    service_login </dev/null
else
    tar czf - -C "$root" . | service_login
fi
