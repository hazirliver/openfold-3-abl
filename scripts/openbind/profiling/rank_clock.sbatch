#!/bin/bash
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:8
#SBATCH --mem=512G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --job-name=of3-clock
#SBATCH --output=job.log

# Two tiny continuations with an optional final stock check. No timed updates.
set -euo pipefail
umask 077
export ROOT="$PWD"
[[ $ROOT == "$STAGE"/profiling/clock-???????? && $RUNTIME == 8399 ]]
[[ $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 8 && $SLURM_JOB_ID =~ ^[1-9][0-9]*$ ]]
[[ $1 =~ ^[0-9a-f]{64}$ ]]
echo "$1  source.sha256" | sha256sum --quiet -c -
sha256sum --quiet -c source.sha256
(
    cd "$STAGE"
    sha256sum --quiet -c "$ROOT/subset.sha256"
    sha256sum --quiet -c tiny.sha256
)
unset OF3_CLOCK OF3_CLOCK_DETAIL PAIR_ROOT
export OF3_TRAIN_SEED=42
mode=$(<selection)
extra_roles=()
if [[ $mode == restart-recheck ]]; then
    extra_roles=(recheck)
    mode=restart
fi
second=$mode
if [[ $second == details ]]; then second=clocked; fi
if [[ $second =~ ^(resume|restart)$ ]]; then mkdir resume resume/control resume/repeat; fi
if [[ $second =~ ^(publish|restart)$ ]]; then
    mkdir publish publish/control publish/repeat
fi
if [[ $second == publish ]]; then second=repeat; fi
if [[ $second == reduce ]]; then mkdir reduce reduce/control reduce/repeat; fi
if [[ $second == stable ]]; then mkdir stable stable/control stable/repeat; fi
if [[ $second =~ ^(boundary|reduce|stable)$ ]]; then mkdir boundary boundary/control boundary/repeat; fi
if [[ $second =~ ^(entry|resume|boundary|reduce|stable|restart)$ ]]; then
    second=repeat
    mkdir entry entry/control entry/repeat
fi
[[ $second == clocked || $second == repeat ]]
mkdir control "$second" control/runs "$second/runs"
clocks=()
if (( ${#extra_roles[@]} )); then
    mkdir recheck recheck/runs {entry,resume,publish}/recheck
fi
if [[ $second == clocked ]]; then mkdir clock; fi
export ROLE
for ROLE in control "$second" "${extra_roles[@]}"; do
    if [[ $ROLE == clocked ]]; then
        export OF3_CLOCK="$ROOT/clock"
        if [[ $(<selection) == details ]]; then export OF3_CLOCK_DETAIL=1; fi
    fi
    date -u "+%s.%N $ROLE begin" >> boundaries
    bash "$ROOT/$ROLE.sh" replay cueq 384 node-cueq-384-8034 high
    date -u "+%s.%N $ROLE end" >> boundaries
done
if [[ $second == clocked ]]; then clocks=(clock/rank-?/rank-clock.json); fi
if [[ $(<selection) == details ]]; then
    clocks+=(clock/rank-?/initializer.json clock/rank-0/serialization.json)
fi
if [[ $mode =~ ^(entry|resume|boundary|reduce|stable|restart)$ ]]; then
    clocks+=(entry/{control,repeat}/rank-?.json)
fi
if [[ $mode =~ ^(resume|restart)$ ]]; then clocks+=(resume/{control,repeat}/rank-?.json); fi
if [[ $mode =~ ^(publish|restart)$ ]]; then clocks+=(publish/{control,repeat}/rank-?.json); fi
if (( ${#extra_roles[@]} )); then
    clocks+=({entry,resume,publish}/recheck/rank-?.json repeat_vs_recheck.json recheck_vs_control.json)
fi
if [[ $(<selection) =~ ^(boundary|reduce|stable)$ ]]; then clocks+=(boundary/{control,repeat}/rank-?.json); fi
if [[ $(<selection) == reduce ]]; then clocks+=(reduce/{control,repeat}/rank-?.json); fi
if [[ $(<selection) == stable ]]; then clocks+=(stable/{control,repeat}/rank-?.json); fi
PYTHONPATH="$ROOT/src" python3 -B -S -m scripts.openbind.profiling.rank_clock_report \
    "$SLURM_JOB_ID" > result.json
test -s result.json
for role in control "$second" "${extra_roles[@]}"; do
    clocks+=("$role"/runs/replay-cueq-384-"$SLURM_JOB_ID"/{inputs.sha256,runner.yaml,summary.json,verified.json,runtime-8399.sha256,dispatch.json,metrics/rank-*.jsonl,replay/epoch-00002/rank-*.pt})
done
sha256sum source.sha256 boundaries endpoint.json result.json "${clocks[@]}" > output.sha256
sha256sum --quiet -c output.sha256
sha256sum output.sha256 > verified
