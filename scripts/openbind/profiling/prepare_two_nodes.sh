#!/bin/bash
# Run from a fresh copy of the suite in the shared stage, with OF3 sources.
set -euo pipefail
umask 077
: "${STAGE:?}" "${RUNTIME:?}"
export OF3_SOURCE="$PWD" OF3_AUDIT_RANKS=16 OF3_PER_NODE=8
test -s "$STAGE/env/runtime-$RUNTIME.sha256"
mkdir preparation
export OF3_TRAIN_SEED=${OF3_TRAIN_SEED:-42}
for crop in 384 "${1:-640}"; do
    [[ $crop =~ ^(384|640|768)$ ]]
    id=$(sbatch --parsable -N1 -n16 --ntasks-per-node=16 --mem=400G -t 01:40:00 \
        -o "$PWD/preparation/audit-$crop.log" scripts/openbind/audit.sbatch "$crop")
    echo "$crop $id" | tee -a preparation/ids
done
# shellcheck disable=SC2016
sed 's|\$STAGE/src|$OF3_SOURCE|g' scripts/openbind/pilot.sbatch > preparation/parent.sbatch
id=$(sbatch --parsable -N2 -n16 --ntasks-per-node=8 -t 02:30:00 \
    -o "$PWD/preparation/parent.log" preparation/parent.sbatch parent native 384)
echo "parent $id" | tee -a preparation/ids
