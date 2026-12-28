"""Measure the tuned Hopper kernels against installed TPF on the 10013 stack.

Run with worker-N for a local rehearsal. Use --check then --submit on the
same idle worker. --emit prints the reader for the private campaign root.
Pass its output to --validate ORIGINAL_JOB TILES_JOB in the local checkout.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import combined_768_stage as stage
from scripts.openbind.profiling import rerun, tpf_optimizer_prefix
from scripts.openbind.profiling import tpf_overlap_pair as overlap
from scripts.openbind.profiling.hopper_checks import require, unique

PLAN = "cec22f1dd60ae94e9e6b3403f39306775e451f249cfe2bf1e7fad9f02cc79622"
HELPERS = "d377b3c89339836a9d27fdf56eefe4033ccf1cb1f5a24802dcb50679efdea7c0"
SMOKE = "bcd9f5a9329b293f1524a9b99b011b342f7d833eb16c35e49e538a6e179f491e"


def evidence():
    """Bind the native comparison and both joint kernels to the same prefix."""
    folder = rerun.ROOT / "docs/research/profiling/hopper-20261225"
    path = folder / "tpf-optimizer-768-prefix.json"
    require(path.resolve(strict=True) == path and rerun.sha(path) == SMOKE)
    prefix = json.loads(path.read_bytes(), object_pairs_hook=unique)
    tpf_optimizer_prefix.prior()
    tpf_optimizer_prefix.validate(prefix, 10110)
    overlap.previous.prior()
    overlap.audit.prior()


def prepare(folder, node):
    with patch.multiple(overlap, PLAN=PLAN, HELPERS=HELPERS):
        cmd, dry, plan = overlap.prepare(folder, node)
    require(
        plan["manifests"]["candidate/core"] == stage.smoke.CORE
        and plan["patch_sha256"] == stage.smoke.PATCH
        and plan["optimizer_prefix_job"] == 10110
        and plan["index_patch_sha256"] == stage.optimizer.index.live.BATCH
        and plan["receiver_loop"] is True
        and plan["expected_calls"]
        == [rerun.PREP_CALL, rerun.CHUNK_CALL, rerun.CLIP_CALL]
        and plan["shared_prefetch"] == 8
        and plan["train_seed"] == 42
        and plan["stop"] == 400
    )
    return cmd, dry, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node", nargs="?")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--emit", action="store_true")
    mode.add_argument("--validate", nargs=2, type=int, metavar=("ORIGINAL", "TILES"))
    args = parser.parse_args()
    if bool(args.node) == bool(args.emit or args.validate):
        parser.error("Pass worker-N only for rehearsal, check or submit")
    if args.validate:
        require(args.validate[0] > args.validate[1] > 10110)
        data = json.load(sys.stdin, object_pairs_hook=unique)
        checked = overlap.validate(data, args.validate)
        print(json.dumps(checked, indent=2, allow_nan=False))
        return
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage.stage(Path(tmp).resolve() / "trial")
        cmd, dry, _ = prepare(folder, args.node or "worker-0")
        if args.emit:
            print((folder / "stack_joint_pair.py").read_text(), end="")
            return
        evidence()
        if args.check or args.submit:
            action = "--submit" if args.submit else "--check"
            subprocess.run([*cmd, action], cwd=folder, check=True)
        else:
            print(dry, end="")


if __name__ == "__main__":
    main()
