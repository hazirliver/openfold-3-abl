#!/bin/bash
# Private derivative of input_probe.sh zip-wide-12-full, 16 logical CPU ranks.
# bash scripts/openbind/profiling/zip16_probe.sh dry worker-N
# With the same OF3_HOST and OF3_STAGE as input_probe.sh, replace dry with
# submit on an idle host. Keep the printed manifest, parity directory and id.
# A completed attempt has parity-JOB.json. Validate it with zip16_proof.py
# --job JOB --manifest SHA. On interruption both arms restart in a fresh
# directory from 8433 step 200. Never combine receipts from separate attempts.
set -euo pipefail
umask 077

zip16_stage() (
    cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
    local dest=$1
    [[ $dest == /* && -d $dest && -z $(ls -A "$dest") ]]
    local src=$PWD/scripts/openbind/profiling
    # Build the exact reader snapshot from the existing depth-12 CPU path.
    python3 -B - "$dest" <<'PY'
from pathlib import Path
import sys
from scripts.openbind.profiling import graph_depth, rerun
root = Path(sys.argv[1]) / "snapshot"
root.mkdir()
plan = rerun.prepare(root, "suite", rerun.BASE, 1, experiment="msa-readinto",
                     candidate="cueq", shared_prefetch=12, turbo_runtime=8399,
                     matched_screen=True)
stock = "9825fab601fc56e59ad2d6fbc5887306ec4f51d29cae10391508ad3d1b872935"
if (plan["loader_sha256"] != rerun.READER_LOADERS[12]
        or plan["changes"] != {rerun.EXPERIMENTS["msa-readinto"]: [stock, rerun.READER_SHA256]}
        or plan["shared_prefetch"] != 12 or plan["crop"] != 384
        or plan["turbo_runtime"] != 8399):
    raise ValueError("Unexpected CPU loader snapshot")
graph_depth.sources(root, plan)
PY
    cp scripts/openbind/audit_loader.py "$src"/prefetch_parity.{py,sbatch} \
        "$src"/{zip_stream,zip_replay,archive_cost}.py "$dest/"
    cd "$dest"
    sha256sum --quiet -c - <<'ORIGINAL'
5c9af8cea058391f7153e2d3743a7ada952aaba9de0256eebbc957dda020a851  prefetch_parity.py
4c3f56ad16c092a0fa7c0e9b33ae5111293be3a47f194624ab66428f7d39ab5c  prefetch_parity.sbatch
a91a81cd56c19d34a176f2796f2d5001a92f9500d39358df20230e43f4ff215b  zip_replay.py
f7104cc77ddb35bc1e397102a7beb2de1395db0382f647873a628bd632ec6472  archive_cost.py
6295f30b236e7e8a15eaff0bddd339802f2ba3769cd1ce4e0885fffbbff8341d  audit_loader.py
4cffab3229bbfe32b0fa3e718b0a1ec635f0ce221d8a5a962d3afebf4d7e7a50  zip_stream.py
2964b2cfd812ce13cc902307e9a0fd05a9dde614b5047dbc0b76df94e7ff58f5  snapshot/baseline/src/scripts/openbind/check_audit.py
ORIGINAL
    patch --silent --batch --fuzz=0 -p1 --reject-file=- < "$src/zip-wide.patch"
    patch --silent --batch --fuzz=0 -p1 --reject-file=- < "$src/zip16-parity.patch"
    sha256sum --quiet -c - <<'PATCHED'
c0377a1b9878e9f9482b87cdf6151c6b05c6effee7c19a29263578096bb9c4d7  prefetch_parity.py
677756eba574eb6561c43b4c22c2b85e216298d7a2307470e64677dd89609228  prefetch_parity.sbatch
d33b8e7d200dac0be73c3a89c75a3b750235be49fb1974d6cbd501c0abc5189d  zip_replay.py
e0c0286fc302744b0e90812ecdfa9ed2bf447a9a4efd7efefc614bf9d2023d63  archive_cost.py
PATCHED
    bash -n prefetch_parity.sbatch
    python3 -B - <<'PY'
import archive_cost, prefetch_parity as p, zip_replay
from pathlib import Path
if p.RANKS != 16 or range(16) != zip_replay.RANKS or p.select_depth(Path("snapshot")) != 12:
    raise ValueError("Wrong rank count or depth")
print("16 ranks, 200 updates, depth 12, CPU only")
print("Replay limits (MiB)", p.stream_limits("zip-wide-12-full", archive_cost))
PY
    sha256sum -- *.py *.sbatch snapshot/plan.json snapshot/*/preflight/{core,helpers} > sha256sums
    sha256sum sha256sums
)

# Tests can materialize the exact private snapshot without a remote action.
if [[ ${BASH_SOURCE[0]} != "$0" ]]; then return 0; fi
[[ $# == 2 && $1 =~ ^(dry|submit)$ && $2 =~ ^worker-[0-9]+$ ]] || exit 2
tmp=$(mktemp -d)
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$tmp"' EXIT
zip16_stage "$tmp"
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
d=$(mktemp -d "$STAGE/profiling/parity-XXXXXXXX")
cd "$d"
tar xzf -
sha256sum --quiet -c sha256sums
export PAIR_ROOT="$d/snapshot"
echo "${d##*/}"
unset SBATCH_GRES SBATCH_GPUS SBATCH_GPUS_PER_NODE SBATCH_GPUS_PER_SOCKET SBATCH_GPUS_PER_TASK
sinfo -p main -N -h -t idle -o '%N' | grep -Fxq "$2"
sbatch --parsable -w "$2" -N1 -n16 --ntasks-per-node=16 -c4 --mem=512G \
    --time=01:00:00 -J of3-zip16-cpu prefetch_parity.sbatch zip-wide-12-full | tee id
REMOTE
)
command=$(python3 -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' bash -c "$remote" bash "$OF3_STAGE" "$2")
tar czf - -C "$tmp" . | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
