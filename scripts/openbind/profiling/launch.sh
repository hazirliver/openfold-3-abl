#!/bin/bash
# Source the private pilot.env with export enabled. C is the isolated campaign.
set -euo pipefail
umask 077
tools=$(cd "$(dirname "$0")" && pwd)
cd "${C:?}/src"
arm=${1:?backend}
crop=${2:?crop}
mode=${3:-off}
node=${4:?node}
[[ $arm =~ ^(native|cueq|triton|turboatt|turbomul|turbo)$ && $crop =~ ^(384|640|768)$ ]]
[[ $mode =~ ^(off|markers|torch|nsys|memory|host|cupti|perf|case|paired|prefill)$ ]]
# Some historical modes require additional files from the private campaign.
case "$mode" in
    perf) helper=host_perf.py ;;
    case) helper=capture.py ;;
    cupti) helper=cupti.py ;;
    *) helper= ;;
esac
if [[ -n $helper && ! -s "$tools/$helper" ]]; then
    echo "Mode $mode requires the private campaign helper $helper. No job submitted." >&2
    exit 2
fi
export C STAGE RUNTIME PARENT MODE=$mode ARM=$arm
key=$arm-$crop-$mode
export STOP=${STOP:-400} FIRST=${FIRST:-232} LAST=${LAST:-238} DETAIL_RANK=${DETAIL_RANK:-0}
[[ $STOP =~ ^[0-9]+$ && $FIRST =~ ^[0-9]+$ && $LAST =~ ^[0-9]+$ && $DETAIL_RANK =~ ^[0-7]$ ]]
[[ $mode != off || $STOP == 400 ]]
[[ $STOP -le 400 ]]
[[ $mode != prefill && $mode != paired || $STOP == 244 ]]
[[ $STOP -gt $LAST && $LAST -ge $FIRST && $FIRST -gt 201 ]]
if [[ -n ${RUN_KEY:-} ]]; then
    [[ $RUN_KEY =~ ^[a-zA-Z0-9_-]+$ ]]
    mkdir -p "$C/plan"
    exec 9>"$C/plan/$RUN_KEY.lock"
    flock -n 9
    record="$C/plan/$RUN_KEY"
    if [[ -s $record ]]; then
        prior=$(tail -1 "$record")
        [[ $(cat "$prior/config") == "$arm $crop $mode $FIRST $LAST $STOP $DETAIL_RANK" ]]
        [[ $(cat "$prior/node") == "$node" ]]
        if [[ -e $prior/verified || -e $prior/partial-verified ]]; then
            cat "$prior/id"
            exit 0
        fi
        if [[ -s $prior/id ]]; then
            prior_id=$(cat "$prior/id")
            if [[ -n $(squeue -h -j "$prior_id" -o %T 2>/dev/null || true) ]]; then
                echo "$prior_id"
                exit 0
            fi
        fi
        [[ ${RETRY:-0} == 1 ]] || { echo "Incomplete attempt. Inspect before RETRY=1" >&2; exit 1; }
    fi
fi
attempt=$(mktemp -d "$C/$key.XXXXXXXX")
export ATTEMPT=$attempt
echo "$node" > "$attempt/node"
if [[ -n ${RUN_KEY:-} ]]; then echo "$attempt" >> "$record"; fi
printf '%s %s %s %s %s %s %s\n' "$arm" "$crop" "$mode" "$FIRST" "$LAST" "$STOP" "$DETAIL_RANK" > "$attempt/config"
cp -a "$tools" "$attempt/tools"
# Defer paths and variables to the generated worker script.
# shellcheck disable=SC2016
sed -e 's|\$STAGE/src|$C/src|g' -e 's|run="\$STAGE/runs/|run="$C/runs/|' \
    -e '/^cd "\$C\/src"$/a sha256sum --quiet -c "$C/preflight/core"\nsha256sum --quiet -c "$C/preflight/helpers"\ndate -u +%FT%TZ\nnvidia-smi -q > "$ATTEMPT/gpus"\necho "$run" > "$ATTEMPT/run"' \
    -e '/^srun -N/i date -u +%FT%TZ' \
    -e '/^echo "Checking/i date -u +%FT%TZ' \
    scripts/openbind/pilot.sbatch > "$attempt/job"
if [[ $mode != off ]]; then
    # shellcheck disable=SC2016
    sed -i 's|exec python scripts/openbind/pilot_rank.py|exec bash "$ATTEMPT/tools/rank.sh"|' "$attempt/job"
fi
compiled_pair=0
if [[ -e $tools/zip_receive_rank.py && ! -e $tools/zip_suffix_gc_rank.py ]]; then
    [[ -s $tools/zip_receive.py && -s $tools/receive_rank.py && -s $tools/queue_thread.py ]]
    [[ -s $tools/zip_compare.py && -s $tools/zip_worker.py && $OF3_SHARED_GRAPH_LOOP == 1 ]]
    [[ $mode == off && $STOP == 400 && $OF3_NODES:$OF3_PER_NODE == 1:8 ]]
    [[ $arm == cueq && $crop == 384 && $FIRST:$LAST:$DETAIL_RANK == 232:238:0 ]]
    [[ $OF3_AUDIT_RANKS == 8 && $OF3_TRAIN_SEED == 42 && $node != *,* ]]
    [[ -z ${OF3_OUTER_ONLY:-} && -z ${OF3_REPLAY:-} && ! -e $tools/phase_clock.py ]]
    [[ $C == "$PAIR_ROOT/candidate" && $OF3_OBSERVE == "$PAIR_ROOT/observations/candidate-$RUN_KEY" ]]
    python3 -I -B -S - "$C/src" "$PAIR_ROOT/plan.json" "$RUN_KEY" "${AFTER_OK:-}" <<'ZIP_ORDER'
import json, re, sys
sys.path.insert(0, sys.argv[1])
from scripts.openbind.profiling import zip_receive
plan = json.load(open(sys.argv[2]))
zip_receive.validate_plan(plan)
first, second = (job[1] for job in plan["jobs"])
key, after = sys.argv[3:]
if not (key == first and not after or key == second and re.fullmatch("[1-9][0-9]*", after)):
    raise ValueError("Unexpected depth-12 receiver dependency")
ZIP_ORDER
    [[ $(grep -Fc 'exec python scripts/openbind/pilot_rank.py' "$attempt/job") == 1 ]]
    entry=zip_receive_rank.py
    if [[ -e $tools/zip_gc_clean_rank.py ]]; then
        [[ -s $tools/zip_gc_clean_rank.py && ! -e $tools/zip_gc_rank.py ]]
        entry=zip_gc_clean_rank.py
    elif [[ -e $tools/zip_gc_rank.py ]]; then
        [[ -s $tools/zip_gc_rank.py && -s $tools/trainer_gc.py ]]
        entry=zip_gc_rank.py
        if [[ -e $tools/zip_gc_scheduled_rank.py ]]; then
            [[ -s $tools/zip_gc_schedule.py && -s $tools/zip_gc_scheduled_rank.py ]]
            entry=zip_gc_scheduled_rank.py
        fi
    fi
    sed -i "s|exec python scripts/openbind/pilot_rank\.py|exec python scripts/openbind/profiling/$entry|" "$attempt/job"
    [[ $(grep -Fc "exec python scripts/openbind/profiling/$entry" "$attempt/job") == 1 ]]
elif [[ -e $tools/zip_index_rank.py || -e $tools/zip_norm_rank.py || -e $tools/zip_suffix_rank.py ]]; then
    if [[ -e $tools/zip_suffix_rank.py ]]; then
        [[ ! -e $tools/zip_index_rank.py && ! -e $tools/zip_norm_rank.py ]]
        [[ -s $tools/zip_suffix.py && -s $tools/zip_index.py && ! -e $tools/zip_norm.py ]]
        entry=zip_suffix_rank.py
    elif [[ -e $tools/zip_norm_rank.py ]]; then
        [[ ! -e $tools/zip_index_rank.py && ! -e $tools/norm384_probe.py ]]
        [[ -s $tools/zip_norm.py && -s $tools/pair_norm_grad.py ]]
        entry=zip_norm_rank.py
    else
        [[ -s $tools/zip_index.py ]]
        entry=zip_index_rank.py
    fi
    [[ -s $tools/zip_compare.py && -s $tools/zip_worker.py && ! -e $tools/phase_clock.py ]]
    if [[ -e $tools/zip_index_receiver_rank.py ]]; then
        [[ ! -e $tools/zip_suffix_receiver_rank.py ]]
        [[ $entry == zip_index_rank.py && -s $tools/zip_index_receiver_rank.py ]]
        [[ -s $tools/receive_rank.py && -s $tools/queue_thread.py && -s $tools/receiver_pair.py ]]
        [[ ! -e $tools/zip_gc_rank.py && ! -e $tools/zip_receive_rank.py ]]
        entry=zip_index_receiver_rank.py
    elif [[ -e $tools/zip_suffix_receiver_rank.py ]]; then
        [[ $entry == zip_suffix_rank.py && -s $tools/zip_suffix_receiver_rank.py ]]
        [[ -s $tools/receive_rank.py && -s $tools/queue_thread.py && -s $tools/receiver_pair.py ]]
        [[ ! -e $tools/zip_gc_rank.py ]]
        if [[ -e $tools/zip_suffix_gc_rank.py ]]; then
            [[ -s $tools/zip_receive_rank.py && -s $tools/zip_gc_clean_rank.py ]]
            [[ -s $tools/zip_suffix_gc_rank.py && $OF3_SHARED_GRAPH_LOOP == 1 ]]
            entry=zip_suffix_gc_rank.py
        else
            [[ ! -e $tools/zip_receive_rank.py && ! -e $tools/zip_gc_clean_rank.py ]]
            entry=zip_suffix_receiver_rank.py
        fi
    else
        [[ ! -e $tools/receive_rank.py && ! -e $tools/queue_thread.py ]]
    fi
    [[ $mode == off && $STOP == 400 && $OF3_NODES:$OF3_PER_NODE == 1:8 ]]
    [[ $arm == cueq && $crop == 384 && $FIRST:$LAST:$DETAIL_RANK == 232:238:0 ]]
    [[ $OF3_AUDIT_RANKS == 8 && $OF3_TRAIN_SEED == 42 && $node != *,* ]]
    [[ -z ${OF3_OUTER_ONLY:-} && -z ${OF3_REPLAY:-} && $OF3_SHARED_GRAPH_LOOP == 1 ]]
    [[ $RUN_KEY == clean-1 && $OF3_OBSERVE == "$PAIR_ROOT/observations/${C##*/}-$RUN_KEY" ]]
    if [[ $entry == zip_index_receiver_rank.py ]]; then
        python3 -I -B -S - "$C/src" "$PAIR_ROOT" "$C" "${AFTER_OK:-}" <<'INDEX_ORDER'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from scripts.openbind.profiling import zip_index
zip_index.check_dependency(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
INDEX_ORDER
    elif [[ $entry == zip_suffix_receiver_rank.py || $entry == zip_suffix_gc_rank.py ]]; then
        python3 -I -B -S - "$C/src" "$PAIR_ROOT" "$C" "${AFTER_OK:-}" <<'SUFFIX_ORDER'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from scripts.openbind.profiling import zip_suffix
zip_suffix.check_dependency(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
SUFFIX_ORDER
    else
        [[ $C == "$PAIR_ROOT/baseline" && -z ${AFTER_OK:-} || $C == "$PAIR_ROOT/candidate" && ${AFTER_OK:-} =~ ^[1-9][0-9]*$ ]]
    fi
    [[ $(grep -Fc 'exec python scripts/openbind/pilot_rank.py' "$attempt/job") == 1 ]]
    sed -i "s|exec python scripts/openbind/pilot_rank\\.py|exec python scripts/openbind/profiling/$entry|" "$attempt/job"
    [[ $(grep -Fc "exec python scripts/openbind/profiling/$entry" "$attempt/job") == 1 ]]
elif [[ ${RUN_KEY:-} == candidate-unfused || ${RUN_KEY:-} == candidate-gated ]]; then
    compiled_pair=1
    [[ -s $tools/gate_rank.py && -s $tools/queue_thread.py && ! -e $tools/receive_rank.py && ! -e $tools/bmm_rank.py && ! -e $tools/residual_fast.py ]]
    [[ $mode == off && $STOP == 400 && $OF3_NODES:$OF3_PER_NODE == 1:8 ]]
    [[ -z ${OF3_OUTER_ONLY:-} && ! -e $tools/phase_clock.py && -s $tools/compile_chunk.py ]]
    [[ $RUN_KEY == candidate-unfused && -z ${AFTER_OK:-} || $RUN_KEY == candidate-gated && ${AFTER_OK:-} =~ ^[1-9][0-9]*$ ]]
    [[ $(grep -Fc 'exec python scripts/openbind/pilot_rank.py' "$attempt/job") == 1 ]]
    sed -i 's|exec python scripts/openbind/pilot_rank\.py|exec python scripts/openbind/profiling/gate_rank.py|' "$attempt/job"
    [[ $(grep -Fc 'exec python scripts/openbind/profiling/gate_rank.py' "$attempt/job") == 1 ]]
elif [[ -e $tools/gate_rank.py ]]; then
    echo 'Expected a gated or unfused job' >&2
    exit 2
elif [[ ${RUN_KEY:-} == candidate-plain || ${RUN_KEY:-} == candidate-fused ]]; then
    compiled_pair=1
    [[ -s $tools/residual_fast.py && -s $tools/queue_thread.py && ! -e $tools/receive_rank.py && ! -e $tools/bmm_rank.py ]]
    [[ $mode == off && $STOP == 400 && $OF3_NODES:$OF3_PER_NODE == 1:8 ]]
    [[ -z ${OF3_OUTER_ONLY:-} && ! -e $tools/phase_clock.py && -s $tools/compile_chunk.py ]]
    [[ $RUN_KEY == candidate-plain && -z ${AFTER_OK:-} || $RUN_KEY == candidate-fused && ${AFTER_OK:-} =~ ^[1-9][0-9]*$ ]]
    [[ $(grep -Fc 'exec python scripts/openbind/pilot_rank.py' "$attempt/job") == 1 ]]
    sed -i 's|exec python scripts/openbind/pilot_rank\.py|exec python scripts/openbind/profiling/residual_fast.py|' "$attempt/job"
    [[ $(grep -Fc 'exec python scripts/openbind/profiling/residual_fast.py' "$attempt/job") == 1 ]]
elif [[ -e $tools/residual_fast.py ]]; then
    echo 'Expected a plain or fused residual job' >&2
    exit 2
elif [[ ${RUN_KEY:-} == candidate-adds-original || ${RUN_KEY:-} == candidate-adds-fused ]]; then
    compiled_pair=1
    [[ -s $tools/stack_adds_pair_rank.py && -s $tools/queue_thread.py && -s $tools/receive_rank.py ]]
    [[ $mode == off && $STOP == 400 && $OF3_NODES:$OF3_PER_NODE == 1:8 ]]
    [[ -z ${OF3_OUTER_ONLY:-} && ! -e $tools/phase_clock.py && -s $tools/compile_chunk.py ]]
    [[ $RUN_KEY == candidate-adds-original && -z ${AFTER_OK:-} || $RUN_KEY == candidate-adds-fused && ${AFTER_OK:-} =~ ^[1-9][0-9]*$ ]]
    [[ $(grep -Fc 'exec python scripts/openbind/pilot_rank.py' "$attempt/job") == 1 ]]
    sed -i 's|exec python scripts/openbind/pilot_rank\.py|exec python scripts/openbind/profiling/stack_adds_pair_rank.py|' "$attempt/job"
    [[ $(grep -Fc 'exec python scripts/openbind/profiling/stack_adds_pair_rank.py' "$attempt/job") == 1 ]]
elif [[ -e $tools/stack_adds_pair_rank.py ]]; then
    echo 'Expected an attention addition timing job' >&2
    exit 2
elif [[ ${RUN_KEY:-} == candidate-head-original || ${RUN_KEY:-} == candidate-head-direct ]]; then
    compiled_pair=1
    [[ -s $tools/stack_head_pair_rank.py && -s $tools/queue_thread.py && -s $tools/receive_rank.py ]]
    [[ $mode == off && $STOP == 400 && $OF3_NODES:$OF3_PER_NODE == 1:8 ]]
    [[ -z ${OF3_OUTER_ONLY:-} && ! -e $tools/phase_clock.py && -s $tools/compile_chunk.py ]]
    [[ $RUN_KEY == candidate-head-original && -z ${AFTER_OK:-} || $RUN_KEY == candidate-head-direct && ${AFTER_OK:-} =~ ^[1-9][0-9]*$ ]]
    [[ $(grep -Fc 'exec python scripts/openbind/pilot_rank.py' "$attempt/job") == 1 ]]
    sed -i 's|exec python scripts/openbind/pilot_rank\.py|exec python scripts/openbind/profiling/stack_head_pair_rank.py|' "$attempt/job"
    [[ $(grep -Fc 'exec python scripts/openbind/profiling/stack_head_pair_rank.py' "$attempt/job") == 1 ]]
elif [[ -e $tools/stack_head_pair_rank.py ]]; then
    echo 'Expected a projection layout timing job' >&2
    exit 2
elif [[ ${RUN_KEY:-} == candidate-joint-original || ${RUN_KEY:-} == candidate-joint-tiles ]]; then
    compiled_pair=1
    [[ -s $tools/tpf_joint_route.py && -s $tools/tpf_joint_timing.py ]]
    [[ -s $tools/stack_joint_pair_rank.py && -s $tools/queue_thread.py && -s $tools/receive_rank.py ]]
    [[ $mode == off && $STOP == 400 && $OF3_NODES:$OF3_PER_NODE == 1:8 ]]
    [[ -z ${OF3_OUTER_ONLY:-} && ! -e $tools/phase_clock.py && -s $tools/compile_chunk.py ]]
    [[ $RUN_KEY == candidate-joint-original && -z ${AFTER_OK:-} || $RUN_KEY == candidate-joint-tiles && ${AFTER_OK:-} =~ ^[1-9][0-9]*$ ]]
    [[ $(grep -Fc 'exec python scripts/openbind/pilot_rank.py' "$attempt/job") == 1 ]]
    sed -i 's|exec python scripts/openbind/pilot_rank\.py|exec python scripts/openbind/profiling/stack_joint_pair_rank.py|' "$attempt/job"
    [[ $(grep -Fc 'exec python scripts/openbind/profiling/stack_joint_pair_rank.py' "$attempt/job") == 1 ]]
elif [[ -e $tools/stack_joint_pair_rank.py ]]; then
    echo 'Expected a joint attention timing job' >&2
    exit 2
elif [[ ${RUN_KEY:-} == candidate-compiled || ${RUN_KEY:-} == candidate-batched ]]; then
    compiled_pair=1
    [[ -s $tools/stack_optimizer_pair_rank.py && -s $tools/queue_thread.py && -s $tools/receive_rank.py ]]
    [[ $mode == off && $STOP == 400 && $OF3_NODES:$OF3_PER_NODE == 1:8 ]]
    [[ -z ${OF3_OUTER_ONLY:-} && ! -e $tools/phase_clock.py && -s $tools/compile_chunk.py ]]
    [[ $RUN_KEY == candidate-compiled && -z ${AFTER_OK:-} || $RUN_KEY == candidate-batched && ${AFTER_OK:-} =~ ^[1-9][0-9]*$ ]]
    [[ $(grep -Fc 'exec python scripts/openbind/pilot_rank.py' "$attempt/job") == 1 ]]
    sed -i 's|exec python scripts/openbind/pilot_rank\.py|exec python scripts/openbind/profiling/stack_optimizer_pair_rank.py|' "$attempt/job"
    [[ $(grep -Fc 'exec python scripts/openbind/profiling/stack_optimizer_pair_rank.py' "$attempt/job") == 1 ]]
elif [[ -e $tools/stack_optimizer_pair_rank.py ]]; then
    echo 'Expected a compiled or batched optimizer job' >&2
    exit 2
elif [[ ${RUN_KEY:-} == candidate-control || ${RUN_KEY:-} == candidate-index ]]; then
    compiled_pair=1
    [[ -s $tools/stack_index_pair_rank.py && -s $tools/queue_thread.py && -s $tools/receive_rank.py ]]
    [[ $mode == off && $STOP == 400 && $OF3_NODES:$OF3_PER_NODE == 1:8 ]]
    [[ -z ${OF3_OUTER_ONLY:-} && ! -e $tools/phase_clock.py && -s $tools/compile_chunk.py ]]
    [[ $RUN_KEY == candidate-control && -z ${AFTER_OK:-} || $RUN_KEY == candidate-index && ${AFTER_OK:-} =~ ^[1-9][0-9]*$ ]]
    [[ $(grep -Fc 'exec python scripts/openbind/pilot_rank.py' "$attempt/job") == 1 ]]
    sed -i 's|exec python scripts/openbind/pilot_rank\.py|exec python scripts/openbind/profiling/stack_index_pair_rank.py|' "$attempt/job"
    [[ $(grep -Fc 'exec python scripts/openbind/profiling/stack_index_pair_rank.py' "$attempt/job") == 1 ]]
elif [[ -e $tools/stack_index_pair_rank.py ]]; then
    echo 'Expected a matched indexing comparison' >&2
    exit 2
elif [[ ${RUN_KEY:-} == candidate-stock || ${RUN_KEY:-} == candidate-pack ]]; then
    compiled_pair=1
    [[ -s $tools/bmm_rank.py && -s $tools/queue_thread.py && ! -e $tools/receive_rank.py ]]
    [[ $mode == off && $STOP == 400 && $OF3_NODES:$OF3_PER_NODE == 1:8 ]]
    [[ -z ${OF3_OUTER_ONLY:-} && ! -e $tools/phase_clock.py && -s $tools/compile_chunk.py ]]
    [[ $RUN_KEY == candidate-stock && -z ${AFTER_OK:-} || $RUN_KEY == candidate-pack && ${AFTER_OK:-} =~ ^[1-9][0-9]*$ ]]
    [[ $(grep -Fc 'exec python scripts/openbind/pilot_rank.py' "$attempt/job") == 1 ]]
    sed -i 's|exec python scripts/openbind/pilot_rank\.py|exec python scripts/openbind/profiling/bmm_rank.py|' "$attempt/job"
    [[ $(grep -Fc 'exec python scripts/openbind/profiling/bmm_rank.py' "$attempt/job") == 1 ]]
elif [[ -e $tools/bmm_rank.py ]]; then
    echo 'Expected a stock or packed matrix job' >&2
    exit 2
elif [[ ${RUN_KEY:-} == candidate-sync || ${RUN_KEY:-} == candidate-receive ]]; then
    compiled_pair=1
    [[ -s $tools/receive_rank.py && -s $tools/queue_thread.py ]]
    [[ $mode == off && $STOP == 400 && $OF3_NODES:$OF3_PER_NODE == 1:8 ]]
    [[ -z ${OF3_OUTER_ONLY:-} && ! -e $tools/phase_clock.py && -s $tools/compile_chunk.py ]]
    [[ $RUN_KEY == candidate-sync && -z ${AFTER_OK:-} || $RUN_KEY == candidate-receive && ${AFTER_OK:-} =~ ^[1-9][0-9]*$ ]]
    [[ $(grep -Fc 'exec python scripts/openbind/pilot_rank.py' "$attempt/job") == 1 ]]
    sed -i 's|exec python scripts/openbind/pilot_rank\.py|exec python scripts/openbind/profiling/receive_rank.py|' "$attempt/job"
    [[ $(grep -Fc 'exec python scripts/openbind/profiling/receive_rank.py' "$attempt/job") == 1 ]]
elif [[ -e $tools/receive_rank.py ]]; then
    echo 'Expected a synchronous or background receiver job' >&2
    exit 2
fi
if [[ ${RUN_KEY:-} == candidate-phases || ${RUN_KEY:-} == candidate-placement || $compiled_pair == 1 ]]; then
    [[ $arm == turbo && $crop == 768 && $DETAIL_RANK == 0 ]]
    [[ $FIRST:$LAST == 232:238 && $OF3_AUDIT_RANKS == 8 && $OF3_TRAIN_SEED == 42 ]]
    case "$OF3_NODES:$OF3_PER_NODE" in
        1:8) [[ $node != *,* ]] ;;
        2:4)
            if [[ $node != dry || $STAGE != "$PAIR_ROOT" || $PARENT != rehearsal || $RUNTIME != 0 ]]; then
                [[ $node =~ ^([A-Za-z0-9][A-Za-z0-9_.-]*),([A-Za-z0-9][A-Za-z0-9_.-]*)$ ]]
                [[ ${BASH_REMATCH[1]} != "${BASH_REMATCH[2]}" && ${BASH_REMATCH[1]} != auto && ${BASH_REMATCH[2]} != auto ]]
            fi
            ;;
        *) exit 2 ;;
    esac
    [[ -z ${OF3_REPLAY:-} && $TORCHINDUCTOR_COMPILE_THREADS == 2 ]]
    [[ $OF3_OBSERVE == "$PAIR_ROOT/observations/$RUN_KEY" ]]
    if [[ $RUN_KEY == candidate-control || $RUN_KEY == candidate-compiled ]]; then
        [[ $C == "$PAIR_ROOT/baseline" ]]
    else
        [[ $C == "$PAIR_ROOT/candidate" ]]
    fi
    if [[ $RUN_KEY == candidate-placement ]]; then
        [[ $mode == off && $STOP == 400 && $OF3_NODES:$OF3_PER_NODE == 2:4 ]]
        [[ -z ${OF3_OUTER_ONLY:-} && ! -e $tools/phase_clock.py && -s $tools/compile_chunk.py ]]
    elif [[ $RUN_KEY == candidate-phases ]]; then
        [[ $mode == markers && $STOP == 244 && $OF3_OUTER_ONLY == 1 ]]
        test -s "$tools/phase_clock.py"
    fi
fi
if [[ -f $tools/stack16.py && ${OF3_AUDIT_RANKS:-8} == 16 && $crop == 768 ]]; then
    [[ $arm == turbo && $TORCHINDUCTOR_COMPILE_THREADS == 2 && $DETAIL_RANK == 0 ]]
    [[ $OF3_NODES:$OF3_PER_NODE == 2:8 && $OF3_TRAIN_SEED == 42 ]]
    [[ -z ${OF3_REPLAY:-} && -z ${OF3_OUTER_ONLY:-} ]]
    [[ $C == "$PAIR_ROOT/candidate" && -s $tools/compile_chunk.py ]]
    if [[ $RUN_KEY == candidate-scale ]]; then
        [[ $mode == off && $FIRST:$LAST:$STOP == 232:238:400 ]]
        [[ $OF3_OBSERVE == "$PAIR_ROOT/observations/$RUN_KEY" ]]
    else
        [[ $RUN_KEY == candidate-smoke && $mode == markers && $FIRST:$LAST:$STOP == 202:204:205 ]]
        [[ -z ${OF3_OBSERVE:-} ]]
    fi
fi
if [[ ${RUN_KEY:-} == candidate-nsys ]]; then
    [[ $arm == cueq && $crop == 384 && $mode == nsys && $DETAIL_RANK == 0 ]]
    [[ $FIRST:$LAST:$STOP == 232:238:244 && $OF3_NODES:$OF3_PER_NODE == 1:8 ]]
    [[ $OF3_AUDIT_RANKS == 8 && $OF3_TRAIN_SEED == 42 && $node != *,* ]]
    [[ -z ${OF3_REPLAY:-} && -z ${OF3_OBSERVE:-} && -z ${OF3_OUTER_ONLY:-} ]]
    # Change only the private attempt's rank-zero profiler invocation. Check
    # the worker binary before starting any trainer processes.
    [[ $(grep -c 'nsys profile -t ' "$attempt/tools/rank.sh") == 1 ]]
    sed -i 's/nsys profile -t /nsys profile --cuda-graph-trace=node -t /' "$attempt/tools/rank.sh"
    bash -n "$attempt/tools/rank.sh"
    cat > "$attempt/tools/nsys-support.sh" <<'SUPPORT'
set -euo pipefail
nsys profile --help > "$ATTEMPT/nsys-help" 2>&1
if ! grep -A8 -- '--cuda-graph-trace' "$ATTEMPT/nsys-help" | grep -qw node; then
    echo 'Nsight Systems requires --cuda-graph-trace=node' >&2
    exit 1
fi
nsys --version > "$ATTEMPT/nsys-version"
SUPPORT
    bash -n "$attempt/tools/nsys-support.sh"
    [[ $(grep -c '^srun -N' "$attempt/job") == 1 ]]
    # shellcheck disable=SC2016
    sed -i '/^srun -N/i bash "$ATTEMPT/tools/nsys-support.sh"' "$attempt/job"
fi
if [[ -f $tools/tpf_joint_route.py ]]; then
    [[ $arm == turbo && $crop == 768 && $OF3_NODES:$OF3_PER_NODE == 1:8 ]]
    if [[ -f $tools/tpf_joint_timing.py ]]; then
        [[ $RUN_KEY == candidate-joint-original || $RUN_KEY == candidate-joint-tiles ]]
        [[ $compiled_pair == 1 && $mode == off && $STOP == 400 ]]
    else
        [[ $RUN_KEY == candidate-smoke && $mode == markers && $FIRST:$LAST:$STOP == 202:204:205 ]]
    fi
    [[ $C == "$PAIR_ROOT/candidate" && $OF3_TRAIN_SEED == 42 && $OF3_AUDIT_RANKS == 8 ]]
    [[ -z ${OF3_REPLAY:-} && -z ${OF3_TPF_JOINT:-} && -s $tools/tpf_joint_build.py ]]
    [[ $(grep -c '^srun -N' "$attempt/job") == 1 ]]
    # Build once in private job scratch. All eight ranks see the same files.
    cat > "$attempt/tools/prebuild.sh" <<'JOINT'
OF3_TPF_JOINT=$(mktemp -d "$TMPDIR/joint.XXXXXXXX")
export OF3_TPF_JOINT
PATH="/usr/local/cuda/bin:$PATH" python -B - <<'BUILD'
import json, os, signal
from pathlib import Path
from scripts.openbind.profiling import rerun, tpf_joint_build
signal.alarm(720)
plan = json.loads((Path(os.environ["PAIR_ROOT"])/"plan.json").read_bytes())
if plan["case"] == "stack-joint-pair":
    from scripts.openbind.profiling import stack_joint_pair
    stack_joint_pair.validate_plan(plan)
else:
    rerun.validate_tpf_joint(plan)
receipt = tpf_joint_build.build(expected=plan["tpf_joint_text"])
with (Path(os.environ["ATTEMPT"])/"joint-build.json").open("x") as target:
    json.dump(receipt, target, allow_nan=False)
BUILD
JOINT
    bash -n "$attempt/tools/prebuild.sh"
    # shellcheck disable=SC2016
    sed -i '/^srun -N/i source "$ATTEMPT/tools/prebuild.sh"' "$attempt/job"
fi
if [[ $STOP != 400 ]]; then
    sed -i '/^echo "Checking/,$d' "$attempt/job"
    cat >> "$attempt/job" <<'PREFIX'
audit=AUDIT_$crop
audit_dir=${!audit}
[[ $audit_dir = /* ]] || audit_dir=$STAGE/$audit_dir
if [[ ${RUN_KEY:-} == candidate-nsys || ${RUN_KEY:-} == candidate-phases ]]; then
    reference="$STAGE/${OF3_PROBE_REFERENCE:?}"
elif [[ ${RUN_KEY:-} == candidate-smoke && ${OF3_AUDIT_RANKS:-8} == 16 ]]; then
    [[ -z ${OF3_REPLAY:-} && $STOP == 205 ]]
    # The worker parses backend from its arguments and inherits ARM.
    # The launcher's lowercase arm is local.
    [[ $crop == 384 || ( $crop == 768 && $backend == turbo && $ARM == "$backend" && -f $ATTEMPT/tools/stack16.py ) ]]
    reference="$STAGE/${OF3_GRAPH_REFERENCE:?}"
elif [[ -n ${OF3_REPLAY:-} ]]; then
    clean=$(tail -1 "$C/plan/$OF3_REPLAY")
    test -f "$clean/verified"
    reference=$(cat "$clean/run")
else
    reference="$STAGE/runs/$CONTROL_A"
fi
python "$ATTEMPT/tools/prefix.py" "$run" "$audit_dir" "$reference" > "$ATTEMPT/prefix.json"
if [[ -n ${OF3_REPLAY:-} ]]; then
    python "$ATTEMPT/tools/diagnostics.py" "$run" "$reference"
fi
touch "$ATTEMPT/partial-verified"
exit 0
PREFIX
fi
cat >> "$attempt/job" <<'END'
date -u +%FT%TZ
audit=AUDIT_$crop
audit_dir=${!audit}
[[ $audit_dir = /* ]] || audit_dir=$STAGE/$audit_dir
python scripts/openbind/check_audit.py "$audit_dir" --compare "$run" > "$ATTEMPT/audit.json"
if [[ ${RUN_KEY:-} == candidate-compiled || ${RUN_KEY:-} == candidate-batched ]]; then
    [[ $SLURM_JOB_NUM_NODES:$SLURM_NTASKS:$OF3_PER_NODE == 1:8:8 ]]
    python -m scripts.openbind.profiling.stack_optimizer_pair "$run" "$ATTEMPT" "$RUN_KEY"
fi
if [[ ${RUN_KEY:-} == candidate-control || ${RUN_KEY:-} == candidate-index ]]; then
    [[ $SLURM_JOB_NUM_NODES:$SLURM_NTASKS:$OF3_PER_NODE == 1:8:8 ]]
    python -m scripts.openbind.profiling.stack_index_pair "$run" "$ATTEMPT" "$RUN_KEY"
fi
if [[ ${RUN_KEY:-} == candidate-sync || ${RUN_KEY:-} == candidate-receive ||
      ${RUN_KEY:-} == candidate-adds-original || ${RUN_KEY:-} == candidate-adds-fused ||
      ${RUN_KEY:-} == candidate-head-original || ${RUN_KEY:-} == candidate-head-direct ||
      ${RUN_KEY:-} == candidate-joint-original || ${RUN_KEY:-} == candidate-joint-tiles ||
      ${RUN_KEY:-} == candidate-unfused || ${RUN_KEY:-} == candidate-gated ||
      ${RUN_KEY:-} == candidate-plain || ${RUN_KEY:-} == candidate-fused ||
      ${RUN_KEY:-} == candidate-stock || ${RUN_KEY:-} == candidate-pack ]]; then
    [[ $SLURM_JOB_NUM_NODES:$SLURM_NTASKS:$OF3_PER_NODE == 1:8:8 ]]
    python - "$run" <<'RECEIVER'
import json, os, sys
from pathlib import Path
from scripts.openbind.profiling import queue_thread, rerun, suite
root = Path(os.environ["PAIR_ROOT"])
plan = json.loads((root / "plan.json").read_bytes())
if plan["case"] == "stack-head-pair":
    from scripts.openbind.profiling import stack_head_pair
    stack_head_pair.validate_plan(plan)
    key = os.environ["RUN_KEY"]
    if key not in stack_head_pair.KEYS:
        raise ValueError("Unexpected projection layout arm")
    stack_head_pair.coverage(Path(os.environ["ATTEMPT"]), key.removeprefix("candidate-head-"))
elif plan["case"] == "stack-joint-pair":
    from scripts.openbind.profiling import stack_joint_pair
    stack_joint_pair.validate_plan(plan)
    key = os.environ["RUN_KEY"]
    if key not in stack_joint_pair.KEYS:
        raise ValueError("Unexpected joint attention arm")
    stack_joint_pair.coverage(Path(os.environ["ATTEMPT"]), key.removeprefix("candidate-joint-"))
elif plan["case"] == "stack-adds-pair":
    from scripts.openbind.profiling import stack_adds_pair
    stack_adds_pair.validate_plan(plan)
    key = os.environ["RUN_KEY"]
    if key not in stack_adds_pair.KEYS:
        raise ValueError("Unexpected attention addition arm")
    stack_adds_pair.coverage(Path(os.environ["ATTEMPT"]), key.removeprefix("candidate-adds-"))
elif plan["case"] == "gate-pair":
    from scripts.openbind.profiling import gate_rank
    rerun.validate_gate_pair(plan)
    key = os.environ["RUN_KEY"]
    if key not in rerun.GATE_KEYS:
        raise ValueError("Unexpected gate comparison arm")
    gate_rank.coverage(Path(os.environ["ATTEMPT"]), key == "candidate-gated")
elif plan["case"] == "residual-pair":
    from scripts.openbind.profiling import residual_fast
    rerun.validate_residual_pair(plan)
    key = os.environ["RUN_KEY"]
    if key not in rerun.RESIDUAL_KEYS:
        raise ValueError("Unexpected residual comparison arm")
    residual_fast.coverage(Path(os.environ["ATTEMPT"]), key == "candidate-fused")
elif plan["case"] == "bmm-pair":
    from scripts.openbind.profiling import bmm_rank
    rerun.validate_bmm_pair(plan)
    key = os.environ["RUN_KEY"]
    if key not in rerun.BMM_KEYS:
        raise ValueError("Unexpected matrix comparison arm")
    bmm_rank.coverage(Path(os.environ["ATTEMPT"]), key == "candidate-pack")
else:
    rerun.validate_receiver_pair(plan)
    if os.environ["RUN_KEY"] not in ("candidate-sync", "candidate-receive"):
        raise ValueError("Unexpected receiver comparison arm")
reference = Path(os.environ["STAGE"]) / plan["phase_probe_reference"]
if suite.receiver_evidence(plan, Path(sys.argv[1])) != suite.receiver_evidence(plan, reference, reference=True):
    raise ValueError("Compiled dispatch or heights differ from 9310")
attempt = Path(os.environ["ATTEMPT"])
paths = [attempt / f"rank-{r}/resource-check.json" for r in range(8)]
if sorted(attempt.glob("rank-*/resource-check.json")) != paths:
    raise ValueError("Incomplete receiver resource coverage")
for path in paths:
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Linked receiver resource evidence")
    queue_thread.validate_resources(json.loads(path.read_bytes()), count=200)
if plan["case"] in ("stack-adds-pair","stack-head-pair","stack-joint-pair") or os.environ["RUN_KEY"] == "candidate-receive":
    queue_thread.prefix_stats(attempt, count=200)
elif any(attempt.glob("rank-*/receiver.json")):
    raise ValueError("Unexpected background receiver on synchronous control")
RECEIVER
fi
if [[ ${RUN_KEY:-} == candidate-scale ]]; then
    [[ $SLURM_JOB_NUM_NODES:$SLURM_NTASKS:$OF3_PER_NODE == 2:16:8 ]]
    python - "$run" <<'SCALE'
import os, sys
from pathlib import Path
from scripts.openbind.profiling import graph_depth, rerun, suite
root = Path(os.environ["PAIR_ROOT"])
plan = graph_depth.read(root / "plan.json")
rerun.validate_stack16(plan)
graph_depth.sources(root, plan)
run = Path(sys.argv[1])
calls = graph_depth.read(run / "dispatch.json")
heights = suite.check_chunks(plan, "candidate", calls, run)
suite.check_hybrid(plan,"candidate",calls)
ref = Path(os.environ["STAGE"]) / plan["stack16_smoke_reference"]
if any([r["height"] for r in graph_depth.read(ref / f"chunk-{i:05d}.json")] != h[:5] for i,h in enumerate(heights)):
    raise ValueError("Different shapes on 16-rank smoke and continuation")
SCALE
fi
if [[ ${RUN_KEY:-} == candidate-placement ]]; then
    [[ $SLURM_JOB_NUM_NODES:$SLURM_NTASKS:$OF3_PER_NODE == 2:8:4 ]]
    python - "$run" <<'PLACEMENT'
import json, os, sys
from pathlib import Path
from scripts.openbind.profiling import rerun, suite
plan = json.loads((Path(os.environ["PAIR_ROOT"]) / "plan.json").read_bytes())
rerun.validate_stack_placement(plan)
directory = Path(sys.argv[1])
calls = json.loads((directory / "dispatch.json").read_bytes())
suite.check_chunks(plan, "candidate", calls, directory)
suite.check_hybrid(plan, "candidate", calls)
PLACEMENT
fi
if [[ -f "$C/src/scripts/openbind/profiling/zip_compare.py" ]]; then
    if [[ -f "$C/src/scripts/openbind/profiling/zip_suffix.py" ]]; then
        python -m scripts.openbind.profiling.zip_suffix "$run" "$ATTEMPT" "$RUN_KEY"
    elif [[ -f "$C/src/scripts/openbind/profiling/zip_norm.py" ]]; then
        python -m scripts.openbind.profiling.zip_norm "$run" "$ATTEMPT" "$RUN_KEY"
    elif [[ -f "$C/src/scripts/openbind/profiling/zip_index.py" ]]; then
        python -m scripts.openbind.profiling.zip_index "$run" "$ATTEMPT" "$RUN_KEY"
    elif [[ -f "$C/src/scripts/openbind/profiling/zip_receive.py" ]]; then
        python -m scripts.openbind.profiling.zip_receive "$run" "$ATTEMPT" "$RUN_KEY"
    else
        python -m scripts.openbind.profiling.zip_compare "$run" "$ATTEMPT" "$RUN_KEY"
    fi
fi
touch "$ATTEMPT/verified"
END
bash -n "$attempt/job"
cd "$STAGE"
options=()
if [[ -n ${AFTER_OK:-} ]]; then options+=(--dependency="afterok:$AFTER_OK" --kill-on-invalid-dep=yes); fi
nodes=${OF3_NODES:-1}
per=${OF3_PER_NODE:-8}
[[ $nodes:$per =~ ^(1:8|2:4|2:8)$ || ($nodes:$per == 4:4 && ${RUN_KEY:-} == placement) ]]
limit=02:30:00
if [[ ${OF3_SHARED_GRAPH_LOOP:-0} == 1 ]]; then
    [[ $arm == cueq && $crop == 384 && $mode == off ]]
    if [[ -f $tools/zip16_stage.py ]]; then
        [[ $nodes:$per == 2:8 && $OF3_AUDIT_RANKS == 16 && $OF3_TRAIN_SEED == 42 ]]
        [[ $RUN_KEY == clean-1 && $FIRST:$LAST:$STOP == 232:238:400 ]]
        [[ $OF3_OBSERVE == "$PAIR_ROOT/observations/${C##*/}-$RUN_KEY" ]]
        [[ -s $tools/zip_worker.py && -s $tools/zip_compare.py ]]
        python3 -I -B -S - "$C/src" "$PAIR_ROOT" "$C" "${AFTER_OK:-}" <<'TWO_HOST_ORDER'
import json, re, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from scripts.openbind.profiling import compare_runs, zip16_stage
root, side = map(Path, sys.argv[2:4])
after = sys.argv[4]
plan = json.loads((root / "plan.json").read_bytes())
if "zip16_receive" in plan:
    from scripts.openbind.profiling import zip16_receive
    zip16_receive.validate_plan(plan)
else:
    zip16_stage.validate_plan(plan)
first, second = (row[0] for row in plan["jobs"])
ledger = root / "submission/ids"
if side == root / first:
    if after or ledger.exists() or ledger.is_symlink():
        raise ValueError("Unexpected first two-host job")
elif not (
    side == root / second
    and re.fullmatch("[1-9][0-9]*", after)
    and not ledger.is_symlink()
    and ledger.read_text().splitlines() == [f"{first} clean-1 {after}"]
    and (compare_runs.attempt(root, first, "clean-1") / "id").read_text().strip() == after
):
    raise ValueError("Unexpected two-host dependency")
TWO_HOST_ORDER
        if [[ $node != dry || $STAGE != "$PAIR_ROOT" || $PARENT != rehearsal || $RUNTIME != 0 ]]; then
            [[ $node == *,* && $node != *,*,* && ${node%,*} != "${node#*,}" ]]
            [[ $PARENT == parent-native-384-8433 && $AUDIT_384 == audit-8431 && $RUNTIME == 8399 ]]
        fi
        limit=00:55:00
    else
        [[ $nodes:$per == 1:8 && $RUN_KEY =~ ^clean-[123]$ ]]
        limit=00:45:00
    fi
fi
if [[ ${RUN_KEY:-} == placement ]]; then
    [[ $arm == cueq && $crop == 384 && $mode == off && $STOP == 400 && $((nodes*per)) == 16 ]]
    limit=00:55:00
fi
if [[ ${RUN_KEY:-} == candidate-smoke && $STOP == 205 ]]; then limit=00:15:00; fi
if [[ -f $tools/tpf_joint_route.py && $RUN_KEY == candidate-smoke ]]; then limit=00:20:00; fi
if [[ -f $tools/stack16.py && $nodes:$per == 2:8 && $crop == 768 ]]; then
    if [[ $RUN_KEY == candidate-smoke ]]; then limit=00:20:00; else limit=01:15:00; fi
fi
if [[ ${RUN_KEY:-} == candidate-nsys ]]; then limit=00:20:00; fi
if [[ ${RUN_KEY:-} == candidate-phases ]]; then limit=00:25:00; fi
if [[ ${RUN_KEY:-} == candidate-placement || $compiled_pair == 1 ]]; then limit=01:00:00; fi
if [[ ${RUN_KEY:-} == candidate-markers && $STOP == 400 ]]; then limit=00:50:00; fi
id=$(sbatch --parsable "${options[@]}" -N"$nodes" -n"$((nodes*per))" --ntasks-per-node="$per" --gres="gpu:nvidia_h100_80gb_hbm3:$per" -t "$limit" -w "$node" -J "prof-$key" -o "$attempt/job.log" "$attempt/job" compare "$arm" "$crop" "$PARENT" high)
echo "$id" > "$attempt/id"
printf '%s %s %s\n' "$id" "$attempt" "$node" >> "$C/jobs"
echo "$id"
