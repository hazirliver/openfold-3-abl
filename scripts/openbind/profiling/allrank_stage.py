"""Single tuned diagnostic with autograd shapes on every rank.

Steps 304 to 307 visit every recycle count. Start and end on adjacent
guards. Use worker-N locally, then --check and --submit with an idle node.
"""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from scripts.openbind.profiling import latency_stage as single
from scripts.openbind.profiling import rerun, timeline_768
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

PLAN = "080b681c15c3dce621c9f7ddfa97a7ec5f81d6317222ce9234452b95bb69f0ae"
HELPERS = "dfea6e1d52fa29a29da9bc4ff7881bb93acbff432388af9844a6114ce7563d8b"
TIMELINE = "375936e7e401918c3a4da485874885215b91f59bff6933fdc11b9a6ea7942b6b"


def shape_source(source):
    """Apply the common guarded 303–308 shape window to a private observer."""
    replace(
        source,
        timeline_768.TIMELINE,
        [
            ("FIRST = 232", "FIRST = 303", 1),
            ("LAST = {0: 238, 3: 245}", "LAST = 308", 1),
            ("LAST.get(self.rank, 234)", "LAST", 2),
            ("SHAPES = (3, 233)", "SHAPES = range(304, 308)", 1),
            ("if (self.rank, self.step) == SHAPES:", "if self.step in SHAPES:", 1),
        ],
    )
    require(rerun.sha(source) == TIMELINE)


def stage(root):
    folder = timeline_768.stage(root)
    source = folder / timeline_768.NAME
    shape_source(source)
    reader = folder / "stack_joint_pair.py"
    replace(
        reader,
        rerun.sha(reader),
        [
            (timeline_768.TIMELINE, rerun.sha(source), 1),
            (
                'jobs=[["candidate", key, "off"] for key in reversed(KEYS)]',
                'jobs=[["candidate", KEYS[1], "off"]]',
                1,
            ),
        ],
    )
    original = (
        "    [[ -s candidate/plan/candidate-joint-original && "
        """-s candidate/plan/candidate-joint-tiles ]]
    [[ $(wc -l < submission/ids) == 2 && ! -e submission/profiles ]]
    echo "Hopper kernel timing pair in $PAIR_ROOT/candidate/plan"
"""
    )
    only = (
        "    [[ ! -e candidate/plan/candidate-joint-original && "
        """-s candidate/plan/candidate-joint-tiles ]]
    [[ $(wc -l < submission/ids) == 1 && ! -e submission/profiles ]]
    echo "All-rank shape diagnostic in $PAIR_ROOT/candidate/plan"
"""
    )
    replace(folder / "run_pair.sh", single.LAUNCH, [(original, only, 1)])
    return folder


def rehearsal(folder, node):
    cmd = single.command(node)
    dry = subprocess.check_output(cmd, cwd=folder, text=True)
    plan, _ = json.JSONDecoder(object_pairs_hook=unique).raw_decode(dry)
    digest = hashlib.sha256((json.dumps(plan, indent=2) + "\n").encode()).hexdigest()
    require(
        plan["jobs"] == [["candidate", single.TRIAL, "off"]]
        and plan["manifests"]["candidate/helpers"]
        == plan["manifests"]["baseline/helpers"]
        and plan["manifests"]["candidate/core"] == single.clean.stage.smoke.CORE
        and plan["patch_sha256"] == single.clean.stage.smoke.PATCH
        and plan["tpf_joint_text"] == single.clean.overlap.previous.prefix.pins()
        and plan["optimizer_prefix_job"] == 10110
        and plan["train_seed"] == 42
        and plan["receiver_loop"] is True
        and plan["shared_prefetch"] == 8
        and plan["stop"] == 400
        and plan["timeline_sha256"] == rerun.sha(folder / timeline_768.NAME)
        and [x for x in dry.splitlines() if x.startswith("candidate candidate-")]
        == ["candidate " + single.TRIAL + " 100"]
    )
    return (
        cmd,
        dry,
        (digest, plan["manifests"]["candidate/helpers"], plan["timeline_sha256"]),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("node")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp).resolve() / "trial")
        cmd, dry, pins = rehearsal(folder, args.node)
        require(pins == (PLAN, HELPERS, TIMELINE))
        if args.submit or args.check:
            single.clean.evidence()
            subprocess.run(
                [*cmd, "--submit" if args.submit else "--check"], cwd=folder, check=True
            )
        else:
            print(dry, end="")


if __name__ == "__main__":
    main()
