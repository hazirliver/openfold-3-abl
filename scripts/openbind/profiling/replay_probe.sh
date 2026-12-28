#!/bin/bash
# bash replay_probe.sh dry worker-N repeat-XXXXXXXX 9360 9361 [repeat-YYYYYYYY 9357 9358]
# Either pair may come first or run alone. Use submit with OF3_HOST and OF3_STAGE.
set -euo pipefail
umask 077
[[ $# == 5 || $# == 8 ]] || exit 2
[[ $1 =~ ^(dry|submit)$ && $2 =~ ^worker-[0-9]+$ ]] || exit 2
action=$1
worker=$2
shift 2
pairs=("$@")
if [[ $# == 6 && ( $1 == "$4" || $2 == "$5" ) ]]; then exit 2; fi
while (( $# )); do
    [[ $1 =~ ^repeat-[a-zA-Z0-9]{8}$ ]] || exit 2
    [[ ( $2 == 9360 && $3 == 9361 ) || ( $2 == 9357 && $3 == 9358 ) ]] || exit 2
    shift 3
done
cd "$(dirname "$0")"
bash -n replay_probe.sbatch
python3 -I -B -S -c 'import ast,pathlib; ast.parse(pathlib.Path("replay_compare.py").read_bytes())'
files=(replay_compare.py replay_probe.sbatch)
digest=$(sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1)
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=preflight
trap 'if (( $? )); then echo "Replay submission failed during $phase" >&3; fi' EXIT
exec 3>&2 2>/dev/null
cd "$1"
worker=$2
digest=$3
shift 3
[[ -O pilot.env && ! -L pilot.env ]]
set -a
source ./pilot.env >/dev/null
set +a
[[ "$STAGE" == "$PWD" && ! -L profiling ]]
export RUNTIME=8399
test -s "env/runtime-$RUNTIME.tar"
test -s "env/runtime-$RUNTIME.sha256"
cd profiling
phase=accounting
request=()
while (( $# )); do
    [[ -O $1 && -d $1 && ! -L $1 && -s $1/plan.json ]]
    if [[ $2 == 9360 ]]; then
        keys=(clean-1 clean-2)
    else
        keys=(candidate-sync candidate-receive)
    fi
    [[ $(< "$1/submission/ids") == "candidate ${keys[0]} $2"$'\n'"candidate ${keys[1]} $3" ]]
    for job in "$2" "$3"; do
        status=$(sacct -nX -j "$job" -o State,ExitCode -P)
        [[ $status == 'COMPLETED|0:0' ]]
    done
    hash=$(sha256sum "$1/plan.json" | cut -d' ' -f1)
    request+=("$1 $2 $3 $hash")
    shift 3
done
phase=placement
sinfo -p main -N -h -t idle -o '%N' | grep -Fx "$worker" >/dev/null
phase=staging
folder=$(mktemp -d replay-XXXXXXXX)
cd "$folder"
tar xf - replay_compare.py replay_probe.sbatch
sha256sum replay_compare.py replay_probe.sbatch > sha256sums
[[ $(sha256sum sha256sums | cut -d' ' -f1) == "$digest" ]]
printf '%s\n' "${request[@]}" > request
sha256sum request >> sha256sums
manifest=$(sha256sum sha256sums | cut -d' ' -f1)
for var in "${!SBATCH_@}"; do unset "$var"; done
phase=placement
sinfo -p main -N -h -t idle -o '%N' | grep -Fx "$worker" >/dev/null
phase=submit
printf '%s\n' "$folder"
sbatch --parsable -w "$worker" --chdir="$PWD" replay_probe.sbatch "$manifest" | tee id
REMOTE
)
bash -n -c "$remote"
printf '%d receiver pair(s), CPU only, manifest %s\n' "$((${#pairs[@]} / 3))" "$digest"
if [[ $action == dry ]]; then exit 0; fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -B -S -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$worker" "$digest" "${pairs[@]}")
tar cf - "${files[@]}" | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
