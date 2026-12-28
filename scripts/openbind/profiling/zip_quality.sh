#!/bin/bash
# Re-evaluate six existing checkpoints in a separate private directory.
set -euo pipefail
umask 077
action=${1:?dry, check, or submit}
campaign=${2:?completed repeat directory}
depth=${3:?8 or 12}
job=${4:?completed comparison job}
worker=${5:?idle worker}
[[ $# == 5 && $campaign =~ ^repeat-[a-zA-Z0-9]{8}$ && $depth =~ ^(8|12)$ ]]
[[ $job =~ ^[1-9][0-9]*$ && $worker =~ ^worker-[0-9]+$ ]]
[[ $action =~ ^(dry|check|submit)$ ]]
cd "$(dirname "$0")"
files=(zip_quality.py zip_results.py zip_quality.sbatch)
bash -n zip_quality.sbatch
python3 -B -c 'import ast,sys,pathlib; [ast.parse(pathlib.Path(p).read_bytes()) for p in sys.argv[1:]]' "${files[@]:0:2}"
digest=$(sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1)
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
cd "$1"
test -O pilot.env
set -a
source ./pilot.env >/dev/null
set +a
test "$STAGE" = "$PWD"
export RUNTIME=8399
test -s "env/runtime-$RUNTIME.tar"
test -s "env/runtime-$RUNTIME.sha256"
cd profiling
test -O "$2" && test ! -L "$2" || exit 1
test -s "$2/comparison.json"
[[ $(tail -1 "$2/submission/ids") == "analysis compare $4" ]]
[[ $(sacct -nX -j "$4" -o State,ExitCode -P) == 'COMPLETED|0:0' ]]
sinfo -p main -hN -t idle -o '%N %G' | awk -v w="$5" '$1==w && /h100.*:8/ {ok=1} END {exit !ok}'
if [[ $6 == check ]]; then
    cd "$2"
    PYTHONPATH=candidate/src python3 -B - "$3" | python3 -B -c '
import json,sys
r=json.load(sys.stdin)
if r["analysis_job"]!=int(sys.argv[1]) or len(r["pairs"])!=3:sys.exit(1)
print("Verified six training runs for comparison", r["analysis_job"])' "$4"
    exit
fi
[[ $6 == submit ]]
folder=$(mktemp -d zip-eval-XXXXXXXX)
cd "$folder"
tar xf - zip_quality.py zip_results.py zip_quality.sbatch
sha256sum zip_quality.py zip_results.py zip_quality.sbatch > runner.sha256
[[ $(sha256sum runner.sha256 | cut -d' ' -f1) == "$7" ]]
printf '%s %s %s\n' "$2" "$3" "$4" > config
sha256sum config >> runner.sha256
printf '%s\n' "$folder"
sbatch --parsable -w "$5" --chdir="$PWD" -J of3-zip-eval -o "$PWD/quality.log" zip_quality.sbatch | tee id
REMOTE
)
bash -n -c "$remote"
printf '%s %s %s %s %s %s\n' "$action" "$campaign" "$depth" "$job" "$worker" "$digest"
if [[ $action == dry ]]; then exit 0; fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ ]]
command=$(python3 -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' bash -c "$remote" bash "$OF3_STAGE" "$campaign" "$depth" "$job" "$worker" "$action" "$digest")
if [[ $action == check ]]; then
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" < zip_results.py
else
    tar cf - "${files[@]}" | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
fi
