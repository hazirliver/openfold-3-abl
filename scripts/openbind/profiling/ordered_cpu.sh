#!/bin/bash
# Run from repository root with [--cache] dry|check|submit CAMPAIGN WORKER
set -euo pipefail
umask 077
extra=()
if [[ ${1:-} == --cache ]]; then
    extra=(cache_cpu.py)
    shift
fi
[[ $# == 3 && $1 =~ ^(dry|check|submit)$ && $2 =~ ^repeat-[a-zA-Z0-9]{8}$ && $3 =~ ^worker-[0-9]+$ ]]
folder=$(mktemp -d)
trap 'python3 -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$folder"' EXIT
cp scripts/openbind/profiling/{ordered_cpu.py,ordered_cpu.sbatch,prefetch_parity.py} scripts/openbind/audit_loader.py "$folder/"
if [[ ${#extra[@]} == 1 ]]; then
    cp scripts/openbind/profiling/cache_cpu.py "$folder/"
    sed -i 's|tools/ordered_cpu.py|tools/cache_cpu.py|g;s|of3-ordered-cpu|of3-cache-cpu|' "$folder/ordered_cpu.sbatch"
    [[ $(grep -Fc 'tools/cache_cpu.py' "$folder/ordered_cpu.sbatch") == 2 ]]
fi
cd "$folder"
bash -n ordered_cpu.sbatch
sha256sum ordered_cpu.{py,sbatch} audit_loader.py prefetch_parity.py "${extra[@]}" > inputs.sha256
digest=$(sha256sum inputs.sha256 |cut -d' ' -f1)
echo "CPU only, ranks 2 and 3, $digest"
[[ $1 != dry ]] || exit 0
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
cd "$1"
test -O pilot.env
set -a
source ./pilot.env >/dev/null
set +a
[[ $STAGE == "$PWD" && $PARENT == parent-cueq-384-8051 && ${AUDIT_384##*/} == audit-8047 ]]
[[ -s env/runtime-8399.tar && -O profiling/$2 && -s profiling/$2/plan.json ]]
sinfo -p main -N -h -t idle -o '%N' | grep -Fx "$3"
[[ $4 != check ]] || exit 0
dest=$(mktemp -d "$STAGE/profiling/ordered-XXXXXXXX")
cd "$dest"
tar xf -
[[ $(sha256sum inputs.sha256 | cut -d' ' -f1) == "$5" ]]
sha256sum --quiet -c inputs.sha256
for var in "${!SBATCH_@}"; do unset "$var"; done
echo "${dest##*/}"
sbatch --parsable -w "$3" ordered_cpu.sbatch "$5" "$2" | tee id
REMOTE
)
bash -n -c "$remote"
command=$(python3 -BS -c 'import shlex,sys;print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$2" "$3" "$1" "$digest")
if [[ $1 == check ]]; then
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" </dev/null
else
    tar cf - . | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
fi
