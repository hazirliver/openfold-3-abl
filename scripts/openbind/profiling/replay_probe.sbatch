#!/bin/bash
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --job-name=of3-replay-cpu
#SBATCH --output=/dev/null
# Run from the private replay_probe.sh directory. Never write to an input run.
set -euo pipefail
umask 077
exec >/dev/null 2>&1
tools=$PWD
[[ $tools == "$STAGE"/profiling/replay-???????? && $SLURM_JOB_ID =~ ^[1-9][0-9]*$ ]]
[[ $tools == "$SLURM_SUBMIT_DIR" && -O . && ! -e results ]]
phase=allocation
base=
pending=
# shellcheck disable=SC2329
cleanup() {
    if (( $? )); then
        printf 'Replay verification failed during %s\n' "$phase" > "$tools/failure-$SLURM_JOB_ID.log"
    fi
    cd "$tools"
    python3 -I -B -S -c 'import shutil,sys
for folder in sys.argv[1:]:
    if folder: shutil.rmtree(folder)' "$base" "$pending"
}
trap cleanup EXIT
[[ $RUNTIME == 8399 && $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 1 ]]
[[ $SLURM_CPUS_PER_TASK == 2 && -z ${SLURM_JOB_GPUS:-} && ${SLURM_GPUS_ON_NODE:-0} == 0 ]]
export CUDA_VISIBLE_DEVICES='' WANDB_MODE=disabled PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=42
unset PYTHONPATH PYTHONHOME
phase=manifest
[[ $# == 1 && $1 =~ ^[a-f0-9]{64}$ ]]
printf '%s  sha256sums\n' "$1" | sha256sum --quiet -c -
sha256sum --quiet -c sha256sums
base=$(mktemp -d /tmp/ob0-replay.XXXXXXXX)
export TMPDIR="$base" XDG_CACHE_HOME="$base/cache" TRITON_CACHE_DIR="$base/triton"
export TORCHINDUCTOR_CACHE_DIR="$base/inductor" TORCH_EXTENSIONS_DIR="$base/extensions"
cd "$STAGE"
sha256sum --quiet -c pilot.verified
phase=sources
# Check all requested campaigns before unpickling anything. Import only a
# verified private copy of each snapshot, excluding any stale bytecode caches.
python3 -I -B -S - "$tools" "$base" > "$base/queue" <<'PY'
import hashlib, re, sys
from pathlib import Path
tools, scratch = map(Path, sys.argv[1:])
sys.path.insert(0, str(tools))
from replay_compare import digest, file, read, require, runs

cores = {
    (9360, 9361): (384, "f0036bbbc4c7fe15d919603d9d59ec73bdac05f5d4a5164e1a5569a36121c5f4"),
    (9357, 9358): (768, "5f35067e12feffe1d8c22815502890ec3f8689eb3f919dd5c69f0945163bd925"),
}
runtime = file(Path.cwd() / "env/runtime-8399.sha256").read_bytes()
queue = file(tools / "request").read_text().splitlines()
require(len(queue) in (1, 2))
seen = set()
for row in queue:
    name, sync, receive, expected_plan = row.split()
    require(re.fullmatch(r"repeat-[a-zA-Z0-9]{8}", name))
    jobs = int(sync), int(receive)
    crop, core = cores[jobs]
    require(crop not in seen)
    seen.add(crop)
    root = tools.parent / name
    plan = read(root / "plan.json")
    require(hashlib.sha256((root / "plan.json").read_bytes()).hexdigest() == expected_plan)
    actual, paths = runs(root, jobs)
    require(actual == crop and plan["manifests"]["candidate/core"] == core)
    for run in paths:
        require(file(run / "runtime-8399.sha256").read_bytes() == runtime)
        require(read(run / "summary.json")["provenance"]["runtime"] == runtime.split()[0].decode())
    candidate = root / "candidate"
    entries = {}
    for kind in ("core", "helpers"):
        contents = file(candidate / "preflight" / kind).read_bytes()
        require(hashlib.sha256(contents).hexdigest() == plan["manifests"]["candidate/" + kind])
        for line in contents.decode().splitlines():
            sha, key = line.split("  ", 1)
            require(digest(sha) and key not in entries)
            entries[key] = sha
    require(entries["scripts/openbind/profiling/queue_thread.py"] == plan["receiver_sha256"])
    src = candidate / "src"
    require(src.resolve(strict=True) == src)
    for path in src.rglob("*"):
        require(not path.is_symlink())
        if path.is_dir() or "__pycache__" in path.parts:
            continue
        key = str(path.relative_to(src))
        data = file(path, 256 << 20).read_bytes()
        require(hashlib.sha256(data).hexdigest() == entries.pop(key))
        target = scratch / str(crop) / key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    require(not entries)
    print(crop, name, sync, receive)
PY
phase=runtime
cd "$base"
cp "$STAGE/env/runtime-$RUNTIME."{tar,sha256} .
sha256sum --quiet -c "runtime-$RUNTIME.sha256"
tar xf "runtime-$RUNTIME.tar"
outputs=()
while read -r crop name sync receive; do
    phase="comparison-$crop"
    PATH="$base/venv/bin:$PATH" PYTHONPATH="$base/$crop" \
        "$base/venv/bin/python" -B "$tools/replay_compare.py" \
        "$STAGE/profiling/$name" "$sync" "$receive" </dev/null > "replay-$crop.json"
    # Do not publish unexpected stdout even if a process exits successfully.
    python3 -I -B -S - "$tools" "$crop" "$sync" "$receive" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from replay_compare import COMPONENTS, RANKS, matches, read, require
crop, sync, receive = map(int, sys.argv[2:])
data = read(Path.cwd() / f"replay-{crop}.json")
matches(data, crop=crop, jobs=[sync, receive], world_size=8, global_step=400, next_epoch=2)
require(data.keys() == {"crop", "jobs", "world_size", "global_step", "next_epoch",
                        "digest_equal", "equal", "all_equal", "equal_ranks", "ranks"})
for rank, row in zip(RANKS, data["ranks"], strict=True):
    require(row.keys() == {"rank", "digest_equal", "equal"})
    matches(row, rank=rank)
    require(type(row["digest_equal"]) is bool and row["equal"].keys() == set(COMPONENTS))
    require(all(type(v) is bool for v in row["equal"].values()))
counts = {k: sum(r["equal"][k] for r in data["ranks"]) for k in COMPONENTS}
flags = {k: n == 8 for k, n in counts.items()}
matches(data, equal_ranks=counts, equal=flags, all_equal=all(flags.values()),
        digest_equal=all(r["digest_equal"] for r in data["ranks"]))
PY
    outputs+=("$base/replay-$crop.json")
done < queue
phase=publication
cd "$tools"
printf '%s  sha256sums\n' "$1" | sha256sum --quiet -c -
sha256sum --quiet -c sha256sums
pending=$(mktemp -d "$tools/.results-XXXXXXXX")
cp "${outputs[@]}" "$pending/"
mv -T "$pending" results
pending=
