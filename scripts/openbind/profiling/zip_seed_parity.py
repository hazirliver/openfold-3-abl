"""Stage and validate one CPU-only seed-43 depth-12 replay.

Run python3 -BS -m scripts.openbind.profiling.zip_seed_parity build EMPTY_DIR.
In a fresh private profiling/parity-XXXXXXXX copy, bash submit.sh check or
submit takes WORKER and the printed SHA. Export with bash submit.sh export JOB SHA.
Pipe the JSON into this module's validate EMPTY_DIR JOB --receipt - locally.
No cluster operation is invoked by building or validating a snapshot.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from shutil import copyfile

from scripts.openbind.profiling import graph_depth as graph
from scripts.openbind.profiling import rerun, zip16_proof
from scripts.openbind.profiling.stack_seed_stage import replace_once

require = graph.require
SEED = "a48b66a7847f7a4be56baa8bc79287d293780b3b9bc50b5b2c580f0a44acc837"
MANIFEST = "dff6e8259d8f8f4c613a5dfd7269218f6c30979b1abef027aff7afa161894ef4"
PROBE = "d7ae18736e2629f22b5d65f4c0bf2c2f7467fd6ac51c4c4f9442c581ec70ed95"

# Include the same height field as the two original 9634 epochs. The rank
# reader compares the complete row, in addition to every tensor fingerprint.
_KEY = '        "valid_tokens": valid,'
EDITS = {
    "audit_loader.py": {
        _KEY: _KEY + '\n        "height": int(batch["atom_mask"].shape[-1]),'
    },
    "zip_replay.py": {"RANKS = range(16)": "RANKS = range(8)"},
    "prefetch_parity.py": {
        "RANKS = 16": "RANKS = 8",
        "data_seed=42": "data_seed=43",
        "loader.sampler.seed == 42": "loader.sampler.seed == 43",
        '"SLURM_NTASKS": "16"': '"SLURM_NTASKS": "8"',
        '"OF3_AUDIT_RANKS": "16"': '"OF3_AUDIT_RANKS": "8"',
        '"OF3_TRAIN_SEED": "42"': '"OF3_TRAIN_SEED": "43"',
        "parent-native-384-8433": "parent-cueq-384-9662",
        "audit-8431": "audit-9634",
        "Wrong 16-rank": "Wrong 8-rank",
        "train_seed=42": "train_seed=43",
        "parent_job=8433": "parent_job=9662",
        "audit_job=8431,": (
            "audit_job=9634,\n                seed_receipt_sha256="
            'plan["seed_receipt_sha256"],'
        ),
    },
    "prefetch_parity.sbatch": {
        "#SBATCH --ntasks=16": "#SBATCH --ntasks=8",
        "#SBATCH --ntasks-per-node=16": "#SBATCH --ntasks-per-node=8",
        "--mem=512G": "--mem=256G",
        "of3-zip16-cpu": "of3-zip43-cpu",
        "parent-native-384-8433": "parent-cueq-384-9662",
        "audit-8431": "audit-9634",
        "== 1:16:4": "== 1:8:4",
        "OF3_TRAIN_SEED=42 OF3_AUDIT_RANKS=16": "OF3_TRAIN_SEED=43 OF3_AUDIT_RANKS=8",
        "--crop 384 --seed 42": "--crop 384 --seed 43",
        "-n16 --ntasks-per-node=16": "-n8 --ntasks-per-node=8",
        "Completed 16-rank": "Completed 8-rank",
    },
}

SUBMIT = r"""#!/bin/bash
set -euo pipefail
umask 077
[[ $# == 3 && $3 =~ ^[a-f0-9]{64}$ ]]
[[ $PWD == "$(pwd -P)" && -O . && ${PWD##*/} =~ ^parity-[a-zA-Z0-9]{8}$ ]]
[[ $(sha256sum sha256sums | cut -d' ' -f1) == "$3" ]]
sha256sum --quiet -c sha256sums
if [[ $1 == export ]]; then
    [[ $2 =~ ^[1-9][0-9]+$ && ! -L id && $(< id) == "$2" ]]
    columns=JobID,State,ExitCode,AllocCPUS,AllocNodes,TimelimitRaw,ReqMem,AllocTRES
    info=$(sacct -nXP -j "$2" -o "$columns")
    [[ $info == "$2|COMPLETED|0:0|32|1|60|256G|"* ]]
    [[ $info != *gpu* && $info != *$'\n'* ]]
    [[ -f parity-$2.json && ! -L parity-$2.json ]]
    cat "parity-$2.json"
    exit
fi
[[ $1 =~ ^(check|submit)$ && $2 =~ ^worker-([0-9]|10)$ ]]
[[ ! -e id && ! -L id && ! -e submission.lock ]]
root=$PWD
cd ../..
[[ $root == "$PWD"/profiling/* && -O pilot.env && ! -L pilot.env ]]
set -a
# shellcheck source=/dev/null
source ./pilot.env >/dev/null
set +a
[[ $STAGE == "$PWD" && -s env/runtime-8399.tar ]]
export PARENT=parent-cueq-384-9662 AUDIT_384=audit-9634 RUNTIME=8399
export PAIR_ROOT="$root/snapshot"
seed=$STAGE/profiling/seed-sou8c36i
[[ $(< "$seed/384.id") == 9634 && $(< "$seed/parent.id") == 9662 ]]
pin=ac18ac6085cc5907fb0e1ae4986d3cfb8cc355185cfc1d873cab16c5a8a74f5a
cd "$seed"
[[ $(sha256sum manifest.sha256 | cut -d' ' -f1) == "$pin" ]]
sha256sum --quiet -c manifest.sha256
cd "$root"
PYTHONPATH="$seed/src" python3 -BS - "$STAGE" <<'PY'
import sys
from pathlib import Path
import stack_seed_audit as audit
evidence = audit.extract(Path(sys.argv[1]), 9634, 9635, 9662)
if audit._hash(evidence, canonical=True) != "@SEED@":
    sys.exit("Changed pilot evidence")
PY
for key in "${!SBATCH_@}"; do unset "$key"; done
sinfo -p main -N -h -t idle -o '%N %T' | grep -Fx "$2 idle" >/dev/null
pending=$(squeue -ah -t PENDING -o '%n')
while read -r list; do
    [[ $list == *worker* ]] || continue
    hosts=$(scontrol show hostnames "$list")
    if grep -Fxq "$2" <<< "$hosts"; then exit 1; fi
done <<< "$pending"
if [[ $1 == check ]]; then echo "Verified seed 43 and idle placement"; exit; fi
mkdir submission.lock
sbatch --parsable -w "$2" prefetch_parity.sbatch zip-wide-12-full | tee id
""".replace("@SEED@", SEED)


def verify(path):
    root = Path(path)
    manifest = root / "sha256sums"
    require(
        not manifest.is_symlink() and rerun.sha(manifest) == MANIFEST,
        "Unexpected replay manifest",
    )
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        file = root / name
        require(
            file.resolve() == file.absolute() and rerun.sha(file) == digest,
            "Changed staged input",
        )
    pair = root / "snapshot"
    graph.sources(pair, graph.read(pair / "plan.json"))


def build(path):
    """Reuse the strictly checked per-rank overlay without touching its sources."""
    root = Path(path).absolute()
    probe = rerun.HERE / "zip16_probe.sh"
    require(
        root.resolve() == root
        and not any(root.iterdir())
        and rerun.sha(probe) == PROBE,
        "Expected empty staging directory and original ZIP helper",
    )
    subprocess.run(
        ["bash", "-c", 'source "$1"; zip16_stage "$2"', "_", probe, root],
        stdout=subprocess.DEVNULL,
        check=True,
    )
    for name, edits in EDITS.items():
        file = root / name
        text = file.read_text()
        for old, new in edits.items():
            text = replace_once(text, old, new)
        if name.endswith(".py"):
            compile(text, name, "exec")
        file.write_text(text)
    copyfile(rerun.HERE / "stack_seed_audit.py", root / "stack_seed_audit.py")
    (root / "submit.sh").write_text(SUBMIT)
    for name in ("prefetch_parity.sbatch", "submit.sh"):
        subprocess.run(["bash", "-n", root / name], check=True)
    plan = root / "snapshot/plan.json"
    data = graph.read(plan)
    data.update(
        train_seed=43, parent_job=9662, audit_job=9634, seed_receipt_sha256=SEED
    )
    plan.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    manifest = root / "sha256sums"
    names = {line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}
    names.update(("stack_seed_audit.py", "submit.sh"))
    rerun.manifest(manifest, {name: rerun.sha(root / name) for name in names})
    verify(root)
    return MANIFEST


def validate(receipt, *, job):
    """Require exact scope, tensor parity and reconciled nested worker windows."""
    require(type(job) is int and job > 9662, "Invalid replay job")
    schema = zip16_proof.schema()
    schema.update(
        job=job,
        manifest_sha256=MANIFEST,
        train_seed=43,
        parent_job=9662,
        audit_job=9634,
        seed_receipt_sha256=SEED,
        ranks=8,
        audited_batches_per_arm=1600,
        matched_batches=1600,
    )
    # Adapt all rank lists, leaving limits and window validation unchanged.
    for side in zip16_proof.SIDES:
        rows = [schema[side], *(w[side] for w in schema["stream"].values())]
        for row in rows:
            for key, value in row.items():
                if key.endswith("_by_rank"):
                    row[key] = value[:8]
    zip16_proof.checks.expect(receipt, schema)
    require(
        receipt["baseline"]["tensors"] == receipt["candidate"]["tensors"] >= 1600,
        "Mismatched tensors",
    )
    for side in zip16_proof.SIDES:
        zip16_proof.check_windows(receipt, side)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("build").add_argument("directory", type=Path)
    check = actions.add_parser("validate")
    check.add_argument("directory", type=Path)
    check.add_argument("job", type=int)
    check.add_argument("--receipt", help="JSON path or - for stdin")
    args = parser.parse_args()
    if args.action == "build":
        print(build(args.directory))
        return
    verify(args.directory)
    source = args.receipt or args.directory / f"parity-{args.job}.json"
    raw = sys.stdin.read() if source == "-" else Path(source).read_bytes()
    record = json.loads(raw, object_pairs_hook=zip16_proof.checks.unique)
    print(json.dumps(validate(record, job=args.job), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
