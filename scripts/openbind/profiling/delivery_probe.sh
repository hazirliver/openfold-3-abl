#!/bin/bash
# Usage: bash delivery_probe.sh dry worker-N repeat-XXXXXXXX
# Replace dry with submit to check the 9360/9361 pair on an idle host.
set -euo pipefail
umask 077
[[ $# == 3 && $1 =~ ^(dry|submit)$ && $2 =~ ^worker-[0-9]+$ ]] || exit 2
[[ $3 =~ ^repeat-[A-Za-z0-9]{8}$ ]] || exit 2
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'python3 -I -B -S -c "import shutil,sys;shutil.rmtree(sys.argv[1])" "$tmp"' EXIT
cp delivery_probe.sbatch delivery_parity.py prefetch_parity.py ../audit_loader.py "$tmp/"
cd "$tmp"
sha256sum --quiet -c - <<'PINS'
6295f30b236e7e8a15eaff0bddd339802f2ba3769cd1ce4e0885fffbbff8341d  audit_loader.py
5c9af8cea058391f7153e2d3743a7ada952aaba9de0256eebbc957dda020a851  prefetch_parity.py
PINS
bash -n delivery_probe.sbatch
python3 -I -B -S -c 'import ast,pathlib;[ast.parse(p.read_bytes()) for p in pathlib.Path().glob("*.py")]'
files=(audit_loader.py delivery_parity.py prefetch_parity.py delivery_probe.sbatch)
sha256sum "${files[@]}" > sha256sums
digest=$(sha256sum sha256sums | cut -d' ' -f1)
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
cd "$1"
[[ -O pilot.env && ! -L pilot.env && ! -L profiling ]]
set -a
source ./pilot.env >/dev/null
set +a
[[ "$STAGE" == "$PWD" ]]
export RUNTIME=8399 AUDIT_384=audit-8047 PARENT=parent-cueq-384-8051
export PAIR_ROOT="$STAGE/profiling/$3"
[[ -O $PAIR_ROOT && ! -L $PAIR_ROOT && -d $PAIR_ROOT ]]
test -s "env/runtime-$RUNTIME.tar"
test -s "env/runtime-$RUNTIME.sha256"
for rank in {00000..00007}; do
    test -s "$AUDIT_384/rank-$rank.jsonl"
    test -s "runs/$PARENT/replay/epoch-00001/rank-$rank.pt"
done
cd "$PAIR_ROOT"
[[ $(< submission/ids) == $'candidate clean-1 9360\ncandidate clean-2 9361' ]]
echo 'b1727ae94ef7a5e4ccc8ebd1d083c71c426bbbf9051ccb1f1631b9c77d5b7a67  plan.json' | sha256sum --quiet -c -
[[ $(sacct -nXP -j 9360,9361 -o JobID,State,ExitCode | sort) == $'9360|COMPLETED|0:0\n9361|COMPLETED|0:0' ]]
sinfo -p main -N -h -t idle -o '%N' | grep -Fx "$2" >/dev/null
dir=$(mktemp -d "$STAGE/profiling/delivery-XXXXXXXX")
cd "$dir"
tar xzf - delivery_probe.sbatch delivery_parity.py prefetch_parity.py audit_loader.py sha256sums
echo "$4  sha256sums" | sha256sum --quiet -c -
sha256sum --quiet -c sha256sums
for var in "${!SBATCH_@}"; do unset "$var"; done
sinfo -p main -N -h -t idle -o '%N' | grep -Fx "$2" >/dev/null
echo "${dir##*/}"
sbatch --parsable --chdir="$PWD" -w "$2" delivery_probe.sbatch "$4" | tee id
REMOTE
)
bash -n -c "$remote"
echo "8 logical ranks, one shared CUDA device for the receiver thread, manifest $digest"
[[ $1 == submit ]] || exit 0
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -B -S -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$2" "$3" "$digest")
tar czf - "${files[@]}" sha256sums | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
