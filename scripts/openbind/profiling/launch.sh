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
[[ $arm =~ ^(native|cueq|triton)$ && $crop =~ ^(384|640|768)$ ]]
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
sed -e 's|\$STAGE/src|$C/src|g' -e 's|run="\$STAGE/runs/|run="$C/runs/|' \
    -e '/^cd "\$C\/src"$/a sha256sum --quiet -c "$C/preflight/core"\nsha256sum --quiet -c "$C/preflight/helpers"\ndate -u +%FT%TZ\nnvidia-smi -q > "$ATTEMPT/gpus"\necho "$run" > "$ATTEMPT/run"' \
    -e '/^srun -N/i date -u +%FT%TZ' \
    -e '/^echo "Checking/i date -u +%FT%TZ' \
    scripts/openbind/pilot.sbatch > "$attempt/job"
if [[ $mode != off ]]; then
    sed -i 's|exec python scripts/openbind/pilot_rank.py|exec bash "$ATTEMPT/tools/rank.sh"|' "$attempt/job"
fi
if [[ $STOP != 400 ]]; then
    sed -i '/^echo "Checking/,$d' "$attempt/job"
    cat >> "$attempt/job" <<'PREFIX'
audit=AUDIT_$crop
audit_dir=${!audit}
[[ $audit_dir = /* ]] || audit_dir=$STAGE/$audit_dir
python "$ATTEMPT/tools/prefix.py" "$run" "$audit_dir" "$STAGE/runs/$CONTROL_A" > "$ATTEMPT/prefix.json"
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
touch "$ATTEMPT/verified"
END
bash -n "$attempt/job"
cd "$STAGE"
options=()
if [[ -n ${AFTER_OK:-} ]]; then options+=(--dependency="afterok:$AFTER_OK" --kill-on-invalid-dep=yes); fi
id=$(sbatch --parsable "${options[@]}" -N1 -n8 -t 02:30:00 -w "$node" -J "prof-$key" -o "$attempt/job.log" "$attempt/job" compare "$arm" "$crop" "$PARENT" high)
echo "$id" > "$attempt/id"
printf '%s %s %s\n' "$id" "$attempt" "$node" >> "$C/jobs"
echo "$id"
