"""Repeat the combined 9799 trial on seed 43, with an installed control first."""

import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack_seed_audit as audit
from scripts.openbind.profiling import stack_seed_pair_prepare as seed
from scripts.openbind.profiling import stack_seed_quality as quality
from scripts.openbind.profiling import tpf_dual_pair as trial
from scripts.openbind.profiling import tpf_tri_seed as repeat
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.summarize import require

PARENT, DIGEST = repeat.PARENT, repeat.DIGEST
READER = "stack_dual_seed_pair.py"
SNAPSHOT = "ce0682af48080ba1da0100f4e5ee4a676f7a1131b781c9cdab4f54f4d2e51213"
PLAN = "57e4aee7e0c0c2035e098670aa0d0e5b7d102d16a78f1d4645f591a4a9182769"
PREBUILD42 = "76e503551a65fd08983ad3a8fb085f8a96d71c2748dfdcfe0634695043c22ee3"
PANEL = "8f662478f21885672a66a2f5f9f2c23c33eee44edc45a0727ab8a9c6e22d4a58"


def _base(root):
    require(
        root.resolve(strict=True) == root and not any(root.iterdir()),
        "Expected empty private directory",
    )
    with tempfile.TemporaryDirectory() as tmp:
        tools, prebuild = trial.scratch.stage(Path(tmp).resolve() / "trial")
        subprocess.run(
            [sys.executable, "-BS", "-c", repeat.PREPARE, str(root)],
            cwd=tools.parents[2],
            check=True,
        )
    path = root / "plan.json"
    plan = audit._load(path)
    require(
        audit._digest(path) == trial.PLAN
        and prebuild == PREBUILD42
        and plan["manifests"]["candidate/helpers"]
        == plan["manifests"]["baseline/helpers"]
        == trial.HELPERS
        and plan["jobs"]
        == [["candidate", key, "off"] for key in reversed(trial.scratch.pair.KEYS)],
        "Changed trial-first timing campaign",
    )
    plan["jobs"].reverse()
    return plan


def _control_first(tools):
    # Keep the uninstrumented installed control from 9812. The seed-specific
    # prebuild imports a different plan validator, so bind its new bytes too.
    launch = tools / "launch.sh"
    guard = "candidate-joint-{} && -z ${{AFTER_OK:-}} || $RUN_KEY == candidate-joint-{}"
    seed.rewrite(
        launch, {guard.format("tiles", "original"): guard.format("original", "tiles")}
    )
    _, payload = launch.read_bytes().split(b"<<'JOINT'\n")
    script, _ = payload.split(b"\nJOINT\n")
    prebuild = hashlib.sha256(script + b"\n").hexdigest()
    seed.rewrite(
        tools / "stack_joint_pair.py",
        {
            "for key in reversed(KEYS)],": "for key in KEYS],",
            "< tiles_job < original_job": "< original_job < tiles_job",
            "zip(KEYS[::-1], jobs[::-1], strict=True)]": (
                "zip(KEYS, jobs, strict=True)]"
            ),
            "Expected tiles then original timing jobs": (
                "Expected original then tiles timing jobs"
            ),
            PREBUILD42: prebuild,
        },
    )


def _stage(root, parent, digest):
    return repeat.stage_repeat(root, parent, digest, _base, READER, _control_first)


def build(root):
    from scripts.openbind.profiling import hopper_scorecard as card
    from scripts.openbind.profiling import paired_blocks

    spec = card.DUAL
    first = audit._load(card.ROOT / (spec.timing + ".json"))
    card.timing(spec, 768, first)
    paired_blocks.verify(audit._load(card.ROOT / (spec.timing + "-blocks.json")), first)
    path = card.ROOT / spec.quality
    panel = audit._load(path)
    require(
        panel["quality_job"] == 9835 and audit._digest(path) == PANEL,
        "Changed first checkpoint comparison",
    )
    card.panel(spec, 768, panel)
    require(
        audit._hash(audit._load(repeat.prior.RECEIPT), canonical=True) == DIGEST,
        "Changed parent or CPU audit",
    )
    trial.prior()
    plan = _stage(root, PARENT, DIGEST)
    require(
        quality.snapshot(root) == SNAPSHOT and rerun.sha(root / "plan.json") == PLAN,
        "Changed seed-43 combined timing sources",
    )
    return plan


def launcher(parent, digest, snap):
    return replace_once(
        repeat.launcher(parent, digest, snap),
        "import stack_tri_seed_pair as s",
        "import stack_dual_seed_pair as s",
    )


def dispatch_counts(updates, recycles, name):
    require(name in ("original", "tiles"), "Wrong role")
    if name == "original":
        return dict(custom_build=0, custom_hooks=0)
    return trial.counts(updates, recycles)


def validate(report, first, second):
    return repeat.validate_repeat(
        report, first, second, trial.SMOKE, 9835, dispatch_counts
    )


def run(worker, mode):
    repeat.run_repeat(worker, mode, build, launcher, SNAPSHOT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("dry", "check", "submit"))
    ap.add_argument("worker")
    args = ap.parse_args()
    run(args.worker, args.mode)
