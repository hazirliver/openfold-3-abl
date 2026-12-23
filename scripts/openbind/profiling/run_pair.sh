#!/bin/bash
# Literal job snippets and --wrap variables expand in the scheduled job.
# shellcheck disable=SC2016
# Run from a fresh snapshot root. Never reuse an experiment directory.
set -euo pipefail
umask 077
export PAIR_ROOT="$PWD"
action=${1:?}
node=${2:-auto}
[[ $action == dry || $action == submit ]]
mkdir "$PAIR_ROOT/submission"
if [[ $action == dry ]]; then
    # Actual launcher and generated jobs, with submission replaced locally.
    export STAGE="$PWD" RUNTIME=0 PARENT=rehearsal CONTROL_A=rehearsal
    node=dry
    sbatch() {
        local n
        n=$(wc -l < "$PAIR_ROOT/submission/commands")
        printf '%q ' "$@" >> "$PAIR_ROOT/submission/commands"
        printf '\n' >> "$PAIR_ROOT/submission/commands"
        echo "$((100+n))"
    }
    export -f sbatch
    touch submission/commands
else
    test "$PWD" != "$STAGE"
    if [[ $node == auto ]]; then
        node=$(sinfo -p main -N -h -t idle -o '%N %G' | awk '/h100.*:8/ {print $1}' | sort -u | sed -n '1p')
    fi
    [[ -n $node ]] || { echo 'No idle H100 node. Use --node to queue on a specific node.' >&2; exit 1; }
    test -s "$STAGE/runs/$PARENT/checkpoints/last.ckpt"
fi
python3 - <<'PY' > submission/queue
import json
p=json.load(open('plan.json'))
for side,key,mode in p['jobs']:
 print(side,key,mode,p['backend'],p['crop'],p['rank'],p['first']-1,p['last']+1,400 if mode=='off' else p['stop'])
PY
unset RETRY AFTER_OK
while read -r side key mode backend crop rank lo hi stop; do
    export C="$PAIR_ROOT/$side" RUN_KEY="$key" FIRST="$lo" LAST="$hi" STOP="$stop" DETAIL_RANK="$rank"
    if [[ $action == dry ]]; then
        (cd "$C/src"; sha256sum --quiet -c "$C/preflight/core"; sha256sum --quiet -c "$C/preflight/helpers")
    fi
    id=$(bash "$C/src/scripts/openbind/profiling/launch.sh" "$backend" "$crop" "$mode" "$node")
    [[ $id =~ ^[0-9]+$ ]]
    printf '%s %s %s\n' "$side" "$key" "$id" | tee -a submission/ids
    export AFTER_OK="$id"
done < submission/queue
if [[ $action == dry ]]; then
    for side in baseline candidate; do
        for job in "$side"/*-nsys.*/job; do
            grep -Fq 'exec bash "$ATTEMPT/tools/rank.sh"' "$job"
            grep -Fq 'export PYTHONPATH="$C/src"' "$job"
            grep -Fq 'partial-verified' "$job"
        done
    done
    # Only temporary dry-run directories exist at this point.
    exit 0
fi
export PYTHONDONTWRITEBYTECODE=1
id=$(sbatch --parsable --dependency="afterok:$AFTER_OK" --kill-on-invalid-dep=yes -p main -N1 -n1 -c4 --mem=32G -t 00:45:00 -J of3-compare --chdir="$PAIR_ROOT" -o "$PAIR_ROOT/analysis.log" --wrap='export PYTHONPATH="$PAIR_ROOT/baseline/src"; python3 "$PAIR_ROOT/baseline/src/scripts/openbind/profiling/compare_runs.py" "$PAIR_ROOT"')
printf 'analysis compare %s\n' "$id" | tee -a submission/ids
echo "Results: $PAIR_ROOT/comparison.md"
