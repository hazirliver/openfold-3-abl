"""Stage a single CPU audit for the existing 16-rank seed-43 parent.

Run with an empty directory as the only argument. The builder prints the
manifest digest and performs no scheduler operations. After independent
preflight, the generated submit.sh takes --preflight-verified, the selected
worker and that digest. It must be run from the private campaign directory.
"""

import argparse
import shutil
import tempfile
from pathlib import Path

if __package__:
    from scripts.openbind.profiling import stack_seed_stage as pilot
else:
    import stack_seed_stage as pilot

SOURCE = "ac18ac6085cc5907fb0e1ae4986d3cfb8cc355185cfc1d873cab16c5a8a74f5a"
AUDIT = "9cb70477b636dd589c85621db5c495b0242eae92012e0785225341d3db4b6ff5"
LOADER = "6cadf06cd30acfa8fe180feb0a5adbb61c5ae460ae9dfab888a232a81c75b833"
MANIFEST = "564907067f976815c3190a92c62f4f6e7f199253cf7ca8bb69d21658c8025465"
sha = pilot.rerun.sha

HEADER = """[[ $# == 1 && $1 == 768 ]]
[[ $SLURM_NTASKS:$SLURM_JOB_NUM_NODES:$SLURM_CPUS_PER_TASK == 16:1:4 ]]
[[ -z ${SLURM_JOB_GPUS:-} && $SLURM_JOB_ID =~ ^[1-9][0-9]*$ ]]
[[ ${OF3_AUDIT_MANIFEST:?} =~ ^[a-f0-9]{64}$ ]]
export RUNTIME=8399 OF3_TRAIN_SEED=43 OF3_AUDIT_RANKS=16 OF3_PER_NODE=8
"""

SUBMIT = r"""#!/bin/bash
set -euo pipefail
umask 077
[[ $# == 3 && $1 == --preflight-verified ]] || exit 2
[[ $2 =~ ^worker-([0-9]|10)$ && $3 =~ ^[a-f0-9]{64}$ ]] || exit 2
[[ ${STAGE:?} == /* && $PWD == "$STAGE/profiling/"* ]]
[[ $PWD == "$(pwd -P)" && -O . && ! -L manifest.sha256 ]]
[[ ! -e 768.id && ! -L 768.id && ! -e submission.lock ]]
export STAGE OF3_AUDIT_MANIFEST="$3"
printf '%s  manifest.sha256\n' "$3" | sha256sum --quiet --strict -c -
sha256sum --quiet --strict -c manifest.sha256
worker=$2
sinfo -p main -hN -t idle -o '%N %T' | grep -Fx "$worker idle" >/dev/null
pending=$(squeue -ah -t PENDING -o '%n')
while read -r list; do
    [[ $list == *worker* ]] || continue
    hosts=$(scontrol show hostnames "$list")
    [[ -n $hosts ]]
    if grep -Fxq "$worker" <<< "$hosts"; then exit 1; fi
done <<< "$pending"
for var in "${!SBATCH_@}"; do unset "$var"; done
mkdir submission.lock
id=$(sbatch --parsable -N1 -n16 --ntasks-per-node=16 -c4 --mem=400G \
    -w "$worker" -p main --time=01:40:00 -J of3-cpu43-16-768 \
    -o 'audit-768-%j.log' audit.sbatch 768)
[[ $id =~ ^[1-9][0-9]*$ ]]
(set -C; printf '%s\n' "$id" > 768.id)
printf '%s\n' "$id"
"""


def adapt(script):
    changes = (
        (
            "#SBATCH --ntasks-per-node=8",
            "#SBATCH --ntasks=16\n#SBATCH --ntasks-per-node=16",
        ),
        ("#SBATCH --mem=256G", "#SBATCH --mem=400G"),
        ("#SBATCH --time=01:15:00", "#SBATCH --time=01:40:00"),
        (
            "[[ $SLURM_NTASKS == 8 && $SLURM_JOB_NUM_NODES == 1 ]]\n"
            "export RUNTIME=8399 OF3_TRAIN_SEED=43 OF3_AUDIT_RANKS=8\n",
            HEADER,
        ),
        (
            "sha256sum --quiet -c manifest.sha256",
            """printf '%s  manifest.sha256\\n' "$OF3_AUDIT_MANIFEST" """
            "| sha256sum --quiet --strict -c -\n"
            "sha256sum --quiet --strict -c manifest.sha256",
        ),
        ("crop=${1:-384}\n[[ $crop =~ ^(384|640|768)$ ]]", "crop=768"),
        (
            "sha256sum -c pilot.verified",
            """sha256sum --quiet --strict -c pilot.verified
cmp env/runtime-8399.sha256 runs/parent-native-384-8529/runtime-8399.sha256""",
        ),
    )
    for old, new in changes:
        script = pilot.replace_once(script, old, new)
    return script


def stage(path):
    path = Path(path)
    if path.is_symlink() or not path.is_dir() or any(path.iterdir()):
        raise ValueError("Expected an empty staging directory")
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        if (
            pilot.stage(base) != SOURCE
            or sha(base / "manifest.sha256") != SOURCE
            or sha(base / "audit.sbatch") != AUDIT
            or sha(base / "src/scripts/openbind/audit_loader.py") != LOADER
        ):
            raise ValueError("Changed seed-43 pilot")
        # Preserve the height observer, but leave the original launchers behind.
        shutil.copytree(
            base / "src", path / "src", ignore=shutil.ignore_patterns("*.sbatch")
        )
        (path / "audit.sbatch").write_text(adapt((base / "audit.sbatch").read_text()))
    (path / "submit.sh").write_text(SUBMIT)
    files = sorted(f for f in path.rglob("*") if f.is_file())
    manifest = path / "manifest.sha256"
    manifest.write_text("".join(f"{sha(f)}  {f.relative_to(path)}\n" for f in files))
    if sha(manifest) != MANIFEST:
        raise ValueError("Changed CPU audit or launcher")
    return MANIFEST


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(stage(parser.parse_args().directory))
