#!/bin/bash
# bash stack_adds_quality.sh dry|check|submit repeat-YYSOKNYM worker-N
# bash stack_adds_quality.sh dry|check|submit repeat-AoONs8T5 worker-N --receiver-loop
# Both endpoints use background delivery. Check is read-only.
set -euo pipefail
umask 077
[[ ($# == 3 || $# == 4) && $1 =~ ^(dry|check|submit)$ ]] || exit 2
[[ $3 =~ ^worker-[0-9]+$ ]] || exit 2
action=$1
if [[ $# == 4 ]]; then
    [[ $4 == --receiver-loop && $2 == repeat-AoONs8T5 ]] || exit 2
    first=9588 last=9589
else
    [[ $2 == repeat-YYSOKNYM ]] || exit 2
    first=9518 last=9519
fi
cd "$(dirname "$0")/../../.."
tools=scripts/openbind/profiling
files=("$tools"/{stack_adds_quality,stack_receive_quality,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack_adds_quality.sbatch)
# Keep the exact 9572 runner available, including its archived worker script.
scratch=$(mktemp -d /tmp/of3-adds-panel.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
cp --parents "${files[@]}" "$scratch"
cd "$scratch"
original=$(sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1)
[[ $original == 3f2b9f7a31632cbf6d298f40247387f04be64da3073ef1a5fbb8233141bc80f9 ]] || exit 2
if [[ $# == 4 ]]; then
    python3 -I -BS - "$tools" "$2" "$first" "$last" <<'VARIANT'
import sys
from pathlib import Path
tools, campaign, first, last = sys.argv[1:]
def update(suffix, edits):
    path = Path(tools) / ("stack_adds_quality." + suffix)
    source = path.read_text()
    for old, new in [("repeat-YYSOKNYM", campaign), *edits]:
        if source.count(old) != 1:
            sys.exit("Changed ordered additions panel template")
        source = source.replace(old, new)
    path.write_text(source)
update("sbatch", [])
update("py", [
    ("(9518, 9519)", f"({first}, {last})"),
    ("889f763660dfd99939b861ca4dea86f0cfe53c9ab81be51924c4d29f89240b23",
     "78fb0fd2ab69d8c7e43edb44430f2397ce208ae8c16a6fe6718f9ceb4416fdab"),
    ("1ac436d3403d173eb72339ec577b314e0e21ca87dd9214a1ff712665ade2d614",
     "b97506231e807bcc97284ef2f173f8c92fd0bf40e8ac57678801fef02f999684"),
    ('and plan["adds_rank_sha256"] == ENTRY',
     '''and plan["adds_rank_sha256"] == ENTRY
        and plan["receiver_loop"] is report["receiver_loop"] is True
        and (report["updates"], report["timed_updates"]) == (200, 180)'''),
    ('and arm["coverage"] == coverage',
     '''and type(arm["first_clip_calls"]) is int and arm["first_clip_calls"] == 1
            and panel.zip_results.matches(arm["coverage"], coverage)'''),
    ('and panel.digest(pair.__file__) == READER,',
     '''and panel.digest(pair.__file__) == READER
        and Path(shared.receiver_pair.__file__).resolve() == src / TOOLS / "receiver_pair.py"
        and panel.digest(shared.receiver_pair.__file__)
        == "2a4a3d247cce5e9f6f0986f218c31db7b62d80ac5a84e6034f0ee1a88f329a67",'''),
    ("background_delivery=True", "background_delivery=True, receiver_loop=True"),
])
VARIANT
fi
bash -n "$tools"/stack_adds_quality.sbatch
python3 -I -B -S -c 'import ast,pathlib,sys
for p in sys.argv[1:]: ast.parse(pathlib.Path(p).read_bytes())' "${files[@]:0:6}"
digest=$(sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1)
if [[ $# == 4 ]]; then
    [[ $digest == 715f05e6e1bbbc9c431c7fd120f56fd5abc4f8a635e60a25b74a407e42f0eedd ]] || exit 2
fi
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
phase=preflight
exec 3>&2 2>/dev/null
trap 'if (( $? )); then echo "Addition panel failed during $phase" >&3; fi' EXIT
cd "$1"
campaign=$2
worker=$3
action=$4
digest=$5
case "$campaign:${6-}" in
    repeat-YYSOKNYM:)
        [[ $digest == 3f2b9f7a31632cbf6d298f40247387f04be64da3073ef1a5fbb8233141bc80f9 ]]
        first=9518 last=9519
        candidate=5f35067e12feffe1d8c22815502890ec3f8689eb3f919dd5c69f0945163bd925
        reader=889f763660dfd99939b861ca4dea86f0cfe53c9ab81be51924c4d29f89240b23
        rank=1ac436d3403d173eb72339ec577b314e0e21ca87dd9214a1ff712665ade2d614
        ;;
    repeat-AoONs8T5:--receiver-loop)
        [[ $digest == 715f05e6e1bbbc9c431c7fd120f56fd5abc4f8a635e60a25b74a407e42f0eedd ]]
        first=9588 last=9589
        candidate=43964b46b3040562d82a27e51bc206eaabfb16dbccedbc784f8365bdff389f71
        reader=78fb0fd2ab69d8c7e43edb44430f2397ce208ae8c16a6fe6718f9ceb4416fdab
        rank=b97506231e807bcc97284ef2f173f8c92fd0bf40e8ac57678801fef02f999684
        ;;
    *) exit 2 ;;
esac
[[ -O pilot.env && ! -L pilot.env ]]
set -a
# shellcheck source=/dev/null
source ./pilot.env >/dev/null
set +a
[[ $STAGE == "$PWD" && ! -L profiling ]]
export RUNTIME=8399
test -s env/runtime-8399.tar
test -s env/runtime-8399.sha256
cd profiling
[[ -d $campaign && -O $campaign && ! -L $campaign ]]
[[ $(< "$campaign/submission/ids") == "candidate candidate-adds-original $first"$'\n'"candidate candidate-adds-fused $last" ]]
phase=accounting
for job in "$first" "$last"; do
    [[ $(sacct -nX -j "$job" -o State,ExitCode -P) == 'COMPLETED|0:0' ]]
done
idle_worker() {
    sinfo -p main -hN -t idle -o '%N %G' |
        awk -v w="$worker" '$1==w && /h100.*:8/ {ok=1} END {exit !ok}'
}
phase=placement
idle_worker
phase=verification
for side in baseline candidate; do
    (cd "$campaign/$side/src"
     if [[ $side == baseline ]]; then
         core=4d0522c20049facab515c8c5e4cb4f0be8bf25e0518e4e03cff6a964bd9be98a
     else
         core=$candidate
     fi
     printf '%s  ../preflight/core\n' "$core" | sha256sum --quiet -c -
     sha256sum --quiet -c - <<PINS
0d4666fd54291ded1ec0ade479717becc2457213ac180c1f59dc000a8ba868d6  scripts/openbind/profiling/quality.py
6979c5d96d6437b758514d0d1089d786bbf67abbab6c39323530e560902d0c7b  docs/research/baseline.py
$reader  scripts/openbind/profiling/stack_adds_pair.py
$rank  scripts/openbind/profiling/stack_adds_pair_rank.py
380605c3d53c15a1a474e81bd34c32fada5a232ecd6682af35319e4170494d3a  scripts/openbind/profiling/adds_fast.py
cbc7f8c480c0bfdc883dfbb21d130247fe3573194eac23e30efd53023a7c37c8  scripts/openbind/profiling/stack_index_pair.py
2a4a3d247cce5e9f6f0986f218c31db7b62d80ac5a84e6034f0ee1a88f329a67  scripts/openbind/profiling/receiver_pair.py
PINS
     sha256sum --quiet -c ../preflight/core
     sha256sum --quiet -c ../preflight/helpers)
done
# Read only the approved two-tree comparison. Hash checkpoint bytes on the worker.
proof=$(python3 -I -B -S -X pycache_prefix=/dev/null - "$campaign" "$first" "$last" "${6-}" <<'VERIFY'
import hashlib, sys
from pathlib import Path
root = Path.cwd()/sys.argv[1]
sys.path.insert(0, str(root/"baseline/src"))
from scripts.openbind.profiling import stack_adds_pair as pair, compare_runs
def pin(path):
    if not path.is_file() or path.resolve()!=path: sys.exit(1)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path, sep="  ")
jobs = tuple(map(int, sys.argv[2:4]))
loop = sys.argv[4] == "--receiver-loop"
result = pair.extract(root, *jobs)
if ("receiver_loop" in result) != loop or (loop and result["receiver_loop"] is not True): sys.exit(1)
counts = result["comparison"]
if result["reference_job"] != 9310 or result["smoke_job"] != 9513: sys.exit(1)
if counts["matched_samples"] != 1600 or counts["compiled_calls_per_run"] != 51200: sys.exit(1)
if counts["matched_rank_heights"] != 1600 or counts["matched_replay_ranks"] != 8: sys.exit(1)
pin(root/"plan.json")
pin(root.parents[1]/pair.SMOKE/"plan.json")
for i,(role,job) in enumerate(zip(("original", "fused"), jobs, strict=True)):
    attempt = compare_runs.attempt(root, "candidate", pair.KEYS[i])
    run = compare_runs.run_path(attempt)
    path = run/"checkpoints/last.ckpt"
    if not path.is_file() or path.resolve().parent != path.parent: sys.exit(1)
    if result[role]["job"] != job or result[role]["coverage"][role] != 76800: sys.exit(1)
    if loop and result[role]["first_clip_calls"] != 1: sys.exit(1)
    if result[role]["receiver"]["warmup"]["deliveries"] != 160: sys.exit(1)
    if result[role]["receiver"]["timed"]["deliveries"] != 1440: sys.exit(1)
    pin(run/"verified.json")
    pin(attempt/"job")
    pin(attempt/"tools"/pair.ENTRY)
    if loop:
        pin(run/"dispatch.json")
        pin(run/"summary.json")
if loop:
    for side in ("baseline", "candidate"):
        pin(root/side/"preflight/core")
        pin(root/side/"preflight/helpers")
VERIFY
)
proof_lines=8
if [[ ${6-} == --receiver-loop ]]; then proof_lines=16; fi
[[ $(wc -l <<< "$proof") == "$proof_lines" ]]
if [[ $action == check ]]; then
    echo "Verified completed ordered addition jobs $first/$last"
    exit 0
fi
[[ $action == submit ]]
phase=staging
folder=$(mktemp -d zip-eval-XXXXXXXX)
cd "$folder"
tools=scripts/openbind/profiling
files=("$tools"/{stack_adds_quality,stack_receive_quality,zip_quality,zip_results,zip_compare,zip_replay}.py "$tools"/stack_adds_quality.sbatch)
tar xf - "${files[@]}"
sha256sum "${files[@]}" > runner.sha256
[[ $(sha256sum runner.sha256 | cut -d' ' -f1) == "$digest" ]]
printf '%s\n' "$campaign" > config
sha256sum config >> runner.sha256
printf '%s\n' "$proof" >> runner.sha256
ref=$STAGE/profiling/repeat-T5pUsjOY
sha256sum "$ref/plan.json" "$ref/candidate/runs/compare-turbo-768-9310/verified.json" \
    "$STAGE/runs/parent-cueq-384-8051/verified.json" "$STAGE/env/runtime-8399.sha256" >> runner.sha256
sha256sum --quiet -c runner.sha256
manifest=$(sha256sum runner.sha256 | cut -d' ' -f1)
for var in "${!SBATCH_@}"; do unset "$var"; done
phase=placement
idle_worker
phase=submit
printf '%s\n' "$folder"
sbatch --parsable -w "$worker" --chdir="$PWD" "$tools"/stack_adds_quality.sbatch "$manifest" | tee id
REMOTE
)
bash -n -c "$remote"
printf '%s/%s, 1 H100, 10 evaluations, runner %s\n' "$first" "$last" "$digest"
if [[ $action == dry ]]; then exit 0; fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
command=$(python3 -I -B -S -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$2" "$3" "$action" "$digest" "${4-}")
if [[ $action == check ]]; then
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" </dev/null
else
    tar cf - "${files[@]}" | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
fi
