"""Rehearse concurrent compilation offline on the audited seed-43 dual pair.

build(root) needs an empty scratch directory. The CLI only renders the
two dry jobs with the local scheduler stub. It has no cluster actions.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import graph_depth, rerun
from scripts.openbind.profiling import stack_seed_audit as audit
from scripts.openbind.profiling import stack_seed_pair_prepare as seed
from scripts.openbind.profiling import stack_seed_quality as quality
from scripts.openbind.profiling import tpf_dual_clock as clock
from scripts.openbind.profiling import tpf_dual_seed as dual
from scripts.openbind.profiling import tpf_overlap_pair as first
from scripts.openbind.profiling import tpf_overlap_stage as overlap
from scripts.openbind.profiling.hopper_checks import require

PARENT, DIGEST, READER = dual.PARENT, dual.DIGEST, dual.READER
PREBUILD = first.PREBUILD
KEYS = ("candidate-joint-original", "candidate-joint-tiles")
PLAN = "e7a41a41e40b0e3281e46a46a4c1237d266e01335d07600adddd8f9da63afbb6"
SNAPSHOT = "4e7faee9fafebc8683dc066a035353e0f1381a7cfe4f65c22e16818d8f4b04f2"
HELPERS = "716721b3a299c602774b69c5e29b3be0b67001a7d1728c00c0562e2830500b6f"


def _side(root, side, plan):
    src = root / side / "src"
    tools = src / seed.TOOLS
    manifest = src.parent / "preflight/helpers"
    require(audit._digest(manifest) == plan["manifests"][side + "/helpers"])
    entries = {
        name: stamp
        for stamp, name in (
            line.split("  ", 1) for line in manifest.read_text().splitlines()
        )
    }
    reader = str(seed.TOOLS / READER)
    require(entries.pop(reader) == audit._digest(src / reader))
    # The seed reader excludes itself from its own helper digest.
    old = "".join(f"{v}  {k}\n" for k, v in sorted(entries.items()))
    old_inner = hashlib.sha256(old.encode()).hexdigest()
    old_rank = plan["joint_rank_sha256"]

    # The pinned 9836/9837 stage has already applied the independent seed,
    # parent and launch order. Only the trial's startup changes here.
    with (
        patch.object(overlap.rank, "RANK", old_rank),
        patch.multiple(
            overlap,
            LAUNCH=entries[str(seed.TOOLS / "launch.sh")],
            READER=entries[str(seed.TOOLS / "stack_joint_pair.py")],
        ),
    ):
        names = overlap.rank.adapt(tools)
        require(tuple(names) == overlap.rank.FILES)
        field = 'os.environ["OF3_TRAIN_SEED"] == '
        for name in ("tpf_concurrent_build.py", "tpf_concurrent_gate.py"):
            seed.rewrite(
                tools / name,
                {
                    field + '"42"': field + '"43"',
                    seed.REF + "stack_joint_pair\n": seed.REF
                    + "stack_dual_seed_pair as stack_joint_pair\n",
                },
            )
        require(overlap._launch(tools) == PREBUILD)
        overlap._reader(tools, clock.PREBUILD43, PREBUILD, names)

    rank = audit._digest(tools / dual.repeat.WORKER)
    paths = set(entries) | {str(seed.TOOLS / name) for name in names}
    current = {k: audit._digest(src / k) for k in paths}
    rerun.manifest(manifest, current)
    seed.rewrite(src / reader, {old_rank: rank, old_inner: audit._digest(manifest)})
    current[reader] = audit._digest(src / reader)
    rerun.manifest(manifest, current)
    return rank, audit._digest(manifest)


def build(root):
    """Bind the 9836/9837 workload and change only the staged startup path."""
    root = Path(root).absolute()
    require(
        root.resolve(strict=True) == root and root.is_dir() and not any(root.iterdir())
    )
    plan = dual.build(root)
    (pins,) = {_side(root, side, plan) for side in ("baseline", "candidate")}
    rank, helpers = pins
    plan["joint_rank_sha256"] = rank
    for side in ("baseline", "candidate"):
        plan["manifests"][side + "/helpers"] = helpers
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    verify(root)
    return plan


def verify(root):
    plan = audit._load(root / "plan.json")
    require(
        audit._digest(root / "plan.json") == PLAN
        and quality.snapshot(root) == SNAPSHOT
        and plan["manifests"]["baseline/helpers"]
        == plan["manifests"]["candidate/helpers"]
        == HELPERS
        and plan["jobs"] == [["candidate", key, "off"] for key in KEYS]
    )
    # Check both source trees before importing anything from the stage.
    graph_depth.sources(root, plan)
    code = dual.repeat.VERIFY.replace("stack_tri_seed_pair", Path(READER).stem)
    subprocess.run(
        [sys.executable, "-BS", "-c", code],
        env={"PYTHONPATH": "candidate/src"},
        cwd=root,
        check=True,
        timeout=30,
    )


def rehearse(root):
    root = Path(root).absolute()
    build(root)
    subprocess.run(
        ["bash", "run_pair.sh", "dry"],
        cwd=root,
        env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
        check=True,
        capture_output=True,
        timeout=60,
    )
    ledger = (root / "submission/ids").read_text().splitlines()
    require(ledger == [f"candidate {key} {100 + i}" for i, key in enumerate(KEYS)])
    commands = (root / "submission/commands").read_text().splitlines()
    for i, (key, command) in enumerate(zip(KEYS, commands, strict=True)):
        attempt = Path((root / "candidate/plan" / key).read_text().strip())
        job = (attempt / "job").read_text()
        wrapper = attempt / "tools/prebuild.sh"
        require(
            "-N1 -n8 --ntasks-per-node=8" in command
            and "--gres=gpu:nvidia_h100_80gb_hbm3:8 -t 01:00:00 -w dry" in command
            and command.count("--dependency=") == i
            and command.count("--dependency=afterok:100 --kill-on-invalid-dep=yes") == i
            and job.count(overlap.WRAP + "srun -N") == i
            and job.count('source "$ATTEMPT/tools/prebuild.sh"') == i
            and "stack_dual_seed_pair.postcheck(" in job
            and (audit._digest(wrapper) == PREBUILD if i else not wrapper.exists())
        )
    return ledger


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        rows = rehearse(Path(tmp).resolve())
        print(
            f"Local rehearsal only. Plan {PLAN} helpers {HELPERS} snapshot {SNAPSHOT}"
        )
        print(*rows, sep="\n")
