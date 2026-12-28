#!/bin/bash
# bash scripts/openbind/profiling/lead_cpu.sh dry worker-N [--overlap]
# Use submit with OF3_HOST and OF3_STAGE. Keep the printed manifest digest
# and job number for lead_cpu.py lead-JOB.json --job JOB --manifest SHA.
set -euo pipefail
umask 077
tools_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
source "$tools_dir/zip16_probe.sh"

lead_cpu_stage() (
    local dest=$1
    [[ $dest == /* && -d $dest && -z $(ls -A "$dest") ]]
    cd "$dest"
    # Stage the pinned 16-rank inputs, retaining only bounded replay code.
    mkdir seed
    zip16_stage "$dest/seed" >/dev/null
    mv seed/{snapshot,audit_loader.py,prefetch_parity.py} .
    if [[ ${2:-} == --overlap ]]; then
        mv seed/{zip_stream,zip_replay,archive_cost}.py .
        cp "$tools_dir"/zip_overlap{,_worker}.py .
    fi
    python3 -c 'import shutil;shutil.rmtree("seed")'
    cp "$tools_dir"/lead_cpu.{py,sbatch} .
    cp "$tools_dir/../../../docs/research/profiling/hopper-20261225/zip16-bounded-receive-lead.json" .
    patch --silent --batch --fuzz=0 -p1 --reject-file=- < "$tools_dir/lead_cpu.patch"
    sha256sum --quiet -c - <<'PATCHED'
0ba712c9567f61009ee7d68c3f446c4656b2c08ee169ad5191d1d570a38be139  prefetch_parity.py
PATCHED
    if [[ ${2:-} == --overlap ]]; then
        sed -i 's/^DEPTHS = {"baseline": 12, "candidate": 16}$/DEPTHS = {"baseline": 12, "candidate": 12}/' prefetch_parity.py
    fi
    bash -n lead_cpu.sbatch
    python3 -BS - "${2:-}" <<'PY'
import sys
from pathlib import Path
import lead_cpu as probe
import prefetch_parity as p
rows=probe.schedule()
overlap = sys.argv[1] == "--overlap"
if (p.DEPTHS != (probe.WIDE_DEPTHS if overlap else probe.DEPTHS)
        or Path("zip_overlap_worker.py").is_file() != overlap
        or len(rows)!=p.RANKS or p.select_depth(Path("snapshot"))!=12
        or not all(len(r) == p.STEPS for r in rows)):
    raise ValueError("Wrong replay schedule")
if overlap:
    import zip_overlap_worker,zip_overlap,zip_stream
    print("16 CPU ranks, wide reader, 200 draws, depth 12, same-draw overlap, fixed 9516 clock")
else:
    print("16 CPU ranks, bounded reader, 200 draws, depth 12 then 16, fixed 9516 clock")
PY
    sha256sum -- *.py *.sbatch *.json snapshot/plan.json snapshot/*/preflight/{core,helpers} > sha256sums
    sha256sum sha256sums
)

if [[ ${BASH_SOURCE[0]} != "$0" ]]; then return 0; fi
[[ ( $# == 2 || ( $# == 3 && $3 == --overlap ) ) && $1 =~ ^(dry|submit)$ && $2 =~ ^worker-[0-9]+$ ]] || exit 2
tmp=$(mktemp -d)
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$tmp"' EXIT
lead_cpu_stage "$tmp" "${3:-}"
[[ $1 == submit ]] || exit 0
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ ]]
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
cd "$1"
test -O pilot.env
set -a
source ./pilot.env >/dev/null
set +a
test "$STAGE" = "$PWD"
export RUNTIME=8399 PARENT=parent-native-384-8433 AUDIT_384=audit-8431
test -s "env/runtime-$RUNTIME.tar"
test -s "env/runtime-$RUNTIME.sha256"
test -s "runs/$PARENT/verified.json"
for rank in {00000..00015}; do
    test -s "$AUDIT_384/rank-$rank.jsonl"
    test -s "runs/$PARENT/replay/epoch-00001/rank-$rank.pt"
done
sinfo -p main -N -h -t idle -o '%N' | grep -Fxq "$2"
d=$(mktemp -d "$STAGE/profiling/lead-XXXXXXXX")
cd "$d"
tar xzf -
sha256sum --quiet -c sha256sums
export PAIR_ROOT="$d/snapshot"
echo "${d##*/}"
unset SBATCH_GRES SBATCH_GPUS SBATCH_GPUS_PER_NODE SBATCH_GPUS_PER_SOCKET SBATCH_GPUS_PER_TASK
sinfo -p main -N -h -t idle -o '%N' | grep -Fxq "$2"
sbatch --parsable -w "$2" -N1 -n16 --ntasks-per-node=16 -c4 --mem=512G \
    --time=01:00:00 -J of3-lead-cpu lead_cpu.sbatch | tee id
REMOTE
)
command=$(python3 -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' bash -c "$remote" bash "$OF3_STAGE" "$2")
tar czf - -C "$tmp" . | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
