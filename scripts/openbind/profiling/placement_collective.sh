#!/bin/bash
# dry|check|submit [--four-host] worker-N ... (two or four idle hosts)
set -euo pipefail
umask 077
[[ ${1:-} =~ ^(dry|check|submit)$ ]] || exit 2
action=$1
shift
script=placement_collective.sbatch pin=SBATCH count=2
if [[ ${1:-} == --four-host ]]; then
    shift
    script=placement_collective_32.sbatch pin=SBATCH_32 count=4
fi
[[ $# == "$count" ]] || exit 2
for worker in "$@"; do
    [[ $worker =~ ^worker-[0-9]+$ ]] || exit 2
    [[ $count == 2 || $worker =~ ^worker-([0-9]|10)$ ]] || exit 2
done
[[ $(printf '%s\n' "$@" | sort -u | wc -l) == "$count" ]] || exit 2
cd "$(dirname "$0")"
bash -n "$script"
digest=$(sed -n "s/^$pin = \"\\([0-9a-f]\\{64\\}\\)\"$/\\1/p" placement_collective.py)
[[ $digest =~ ^[0-9a-f]{64}$ && $(sha256sum "$script" | cut -d' ' -f1) == "$digest" ]]
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
cd "$1/profiling"
[[ -O . && ! -L . ]]
command -v all_reduce_perf_mpi >/dev/null
action=$2 script=$3 digest=$4
shift 4
hosts=$(IFS=,; echo "$*")
ready() {
    sinfo -p main -hN -t idle -o '%N %G %T' |
        awk -v workers="$hosts" '
            BEGIN {n=split(workers,w,",")}
            $2~/h100.*:8([(,]|$)/ && $3=="idle" {idle[$1]=1}
            END {for(i=1;i<=n;i++) if(!idle[w[i]]) exit 1}'
}
ready
if [[ $action == check ]]; then
    printf '%s idle H100 hosts ready\n' "$#"
    exit 0
fi
[[ $action == submit ]]
cd "$(mktemp -d collective-XXXXXXXX)"
cat > "$script"
echo "$digest  $script" | sha256sum --quiet -c -
printf '%s\n' "$@" > nodes
for var in "${!SBATCH_@}"; do unset "$var"; done
ready
id=$(sbatch --parsable --deadline="$(date -d '+3 minutes' +%FT%T)" -w "$hosts" --output=job.log "$script")
[[ $id =~ ^[1-9][0-9]*$ ]]
printf '%s\n' "$id" > id
echo "${PWD##*/} $id"
REMOTE
)
bash -n -c "$remote"
echo "$digest  $script"
[[ $action != dry ]] || exit 0
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -B -S -c 'import shlex,sys;print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$action" "$script" "$digest" "$@")
login=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST")
if [[ $action == check ]]; then
    "${login[@]}" "$command" </dev/null
else
    "${login[@]}" "$command" < "$script"
fi
