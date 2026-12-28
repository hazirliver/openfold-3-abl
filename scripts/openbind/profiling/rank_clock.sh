#!/bin/bash
# bash scripts/openbind/profiling/rank_clock.sh dry|check|submit worker-N [--controls|--details|--entry|--resume|--boundary|--reduce|--stable|--publish|--restart|--restart-recheck]
set -euo pipefail
umask 077
[[ $# == 2 || ( $# == 3 && $3 =~ ^--(controls|details|entry|resume|boundary|reduce|stable|publish|restart|restart-recheck)$ ) ]] || exit 2
[[ $1 =~ ^(dry|check|submit)$ && $2 =~ ^worker-([0-9]|10)$ ]] || exit 2
action=$1
worker=$2
mode=${3:-}
if [[ $mode == --restart-recheck ]]; then mode=--restart; fi
second=clocked
if [[ $mode =~ ^--(controls|entry|resume|boundary|reduce|stable|publish|restart)$ ]]; then second=repeat; fi
cd "$(dirname "$0")/../../.."
base=3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569
tools=scripts/openbind/profiling
tmp=$(mktemp -d)
trap 'python3 -c "import shutil,sys;shutil.rmtree(sys.argv[1])" "$tmp"' EXIT
mkdir -p "$tmp/src/$tools" "$tmp/src/docs/research"
git archive "$base" openfold3 pyproject.toml | tar xf - -C "$tmp/src"
cp docs/research/baseline.py "$tmp/src/docs/research/"
cp scripts/openbind/{pilot.sbatch,{check_replay,dispatch,metrics,pilot_rank,replay,summarize,turbo,verify_checkpoint}.py} \
    "$tmp/src/scripts/openbind/"
cp "$tools"/rank_clock{,_replay,_report,_init,_save}.py "$tmp/src/$tools/"
if [[ $mode =~ ^--(entry|resume|boundary|reduce|stable|restart)$ ]]; then
    cp "$tools"/rank_clock_{entry,state,compare_entry}.py "$tmp/src/$tools/"
fi
if [[ $mode =~ ^--(boundary|reduce|stable)$ ]]; then
    cp "$tools/rank_clock_boundary.py" "$tmp/src/$tools/"
fi
if [[ $mode =~ ^--(reduce|stable)$ ]]; then
    cp "$tools/rank_clock_reduce.py" "$tmp/src/$tools/"
fi
if [[ $mode == --stable ]]; then
    cp "$tools/rank_clock_stable.py" "$tmp/src/$tools/"
fi
if [[ $mode =~ ^--(resume|restart)$ ]]; then
    cp "$tools"/rank_clock_{uniform,restore,resume}.py "$tmp/src/$tools/"
fi
if [[ $mode =~ ^--(publish|restart)$ ]]; then
    cp "$tools"/rank_clock_{publication,publish,local_save}.py "$tmp/src/$tools/"
fi
cp "$tools/rank_clock.sbatch" "$tmp/"
cd "$tmp"
echo '9000df5af4e4a27bb60ec777a0e3c063b2a2e5542c096532c8b29e0383b02830  src/scripts/openbind/pilot.sbatch' | sha256sum --quiet -c -
echo '87321812baaea90a82226e8afe03c13c5ee89e17e4d200f614dd53621cad3da0  tiny.sha256' > subset.sha256
sed 's|\$STAGE/src|$ROOT/src|g; s|^run="\$STAGE/runs/|run="$ROOT/$ROLE/runs/|' \
    src/scripts/openbind/pilot.sbatch > control.sh
echo "$second" > selection
if [[ $mode == --details ]]; then echo details > selection; fi
if [[ $mode =~ ^--(entry|resume|boundary|reduce|stable|restart)$ ]]; then
    echo "${3#--}" > selection
    sed -i 's|exec python scripts/openbind/pilot_rank.py|exec python -B -m scripts.openbind.profiling.rank_clock_compare_entry|' control.sh
    grep -Fqx '    exec python -B -m scripts.openbind.profiling.rank_clock_compare_entry "$1"' control.sh
fi
if [[ $mode == --restart ]]; then
    # Match all arms through verification before the final endpoint checks.
    # shellcheck disable=SC2016
    sed -i -e '/^srun -N/i date -u "+%s.%N $ROLE srun" >> "$ROOT/boundaries"' \
        -e '/^echo "Checking the full checkpoint/i date -u "+%s.%N $ROLE trained" >> "$ROOT/boundaries"' control.sh
    # shellcheck disable=SC2016
    echo 'date -u "+%s.%N $ROLE verified" >> "$ROOT/boundaries"' >> control.sh
    [[ $(grep -c '^date -u ' control.sh) == 3 ]]
fi
if [[ $mode == --publish ]]; then
    echo publish > selection
    sed -i 's|exec python scripts/openbind/pilot_rank.py|exec python -B -m scripts.openbind.profiling.rank_clock_publication|' control.sh
    grep -Fqx '    exec python -B -m scripts.openbind.profiling.rank_clock_publication "$1"' control.sh
fi
if [[ $second == clocked ]]; then
    sed 's|exec python scripts/openbind/pilot_rank.py|exec python -B -m scripts.openbind.profiling.rank_clock_replay|' \
        control.sh > clocked.sh
    grep -Fqx '    exec python -B -m scripts.openbind.profiling.rank_clock_replay "$1"' clocked.sh
else
    cp control.sh repeat.sh
fi
scripts=(control.sh "$second.sh" rank_clock.sbatch)
if [[ ${3:-} == --restart-recheck ]]; then
    # Use the last private runtime for all three checks after all wall intervals.
    scripts+=(recheck.sh)
    cp control.sh recheck.sh
    cat >> recheck.sh <<'END'
check_clock_endpoints() {
    {
        printf '["%s","%s",' "$1" "$2"
        CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 python scripts/openbind/check_replay.py \
            "$ROOT/$1/runs/replay-cueq-384-$SLURM_JOB_ID/checkpoints/last.ckpt" \
            "$ROOT/$2/runs/replay-cueq-384-$SLURM_JOB_ID/checkpoints/last.ckpt"
        echo ']'
    } > "$ROOT/$3"
}
check_clock_endpoints repeat control endpoint.json
check_clock_endpoints repeat recheck repeat_vs_recheck.json
check_clock_endpoints recheck control recheck_vs_control.json
END
else
    cat >> "$second.sh" <<'END'
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 python scripts/openbind/check_replay.py \
    "$run/checkpoints/last.ckpt" \
    "$ROOT/control/runs/replay-cueq-384-$SLURM_JOB_ID/checkpoints/last.ckpt" > "$ROOT/endpoint.json"
END
fi
for file in "${scripts[@]}"; do bash -n "$file"; done
grep -Fqx 'run="$ROOT/$ROLE/runs/$stage-$backend-$crop-$SLURM_JOB_ID"' control.sh
grep -Fqx '  prev="$STAGE/runs/$source_run"' control.sh
PYTHONPATH="$PWD/src" python3 -B -S -c 'from scripts.openbind.profiling import rank_clock_report'
find src "${scripts[@]}" selection subset.sha256 -type f -print0 \
  | LC_ALL=C sort -z | xargs -0 sha256sum > source.sha256
sha256sum --quiet -c source.sha256
manifest=$(sha256sum source.sha256 | cut -d ' ' -f1)
printf '%s clock %s %s\n' "$action" "$worker" "$manifest"
[[ $action != dry ]] || exit 0
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ ]]
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
exec 3>&2 2>/dev/null
phase=runtime
trap 'echo "Replay preflight failed during $phase" >&3' ERR
cd "$1"
[[ -O pilot.env && ! -L pilot.env && ! -L profiling ]]
set -a
source ./pilot.env >/dev/null
set +a
test "$PWD" = "$STAGE"
export RUNTIME=8399
test -s env/runtime-8399.tar
test -s env/runtime-8399.sha256
grep -Fxq turbopairformer==0.1.3.post1 env/installed-8399.txt
phase=parent
parent=runs/node-cueq-384-8034
test -s "$parent/verified.json"
test -s "$parent/checkpoints/last.ckpt"
[[ $(readlink "$parent/checkpoints/last.ckpt") =~ ^[^/]+\.ckpt$ ]]
for rank in {0..7}; do test -s "$parent/replay/epoch-00001/rank-0000$rank.pt"; done
phase=subset
tiny=$(sha256sum tiny.sha256 | cut -d ' ' -f1)
[[ $tiny == 87321812baaea90a82226e8afe03c13c5ee89e17e4d200f614dd53621cad3da0 ]]
[[ $(awk '/tiny.sha256$/{print $1}' "$parent/inputs.sha256") == "$tiny" ]]
phase=idle
sinfo -p main -N -h -t idle -o '%N %G %T' | awk -v w="$3" \
  '$1==w && /h100.*:8/ && $NF=="idle" {found=1} END{exit !found}'
if [[ $2 == check ]]; then echo 'Verified inputs and placement'; exit 0; fi
phase=upload
dest=$(mktemp -d "$STAGE/profiling/clock-XXXXXXXX")
cd "$dest"
tar xzf -
echo "$4  source.sha256" | sha256sum --quiet -c -
sha256sum --quiet -c source.sha256
phase=submit
for var in "${!SBATCH_@}"; do unset "$var"; done
echo "${dest##*/}"
sbatch --parsable -w "$3" --chdir="$PWD" --deadline=now+23minutes rank_clock.sbatch "$4" | tee id
REMOTE
)
command=$(python3 -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$action" "$worker" "$manifest")
login=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST")
if [[ $action == check ]]; then
    "${login[@]}" "$command" </dev/null
else
    tar czf - . | "${login[@]}" "$command"
fi
