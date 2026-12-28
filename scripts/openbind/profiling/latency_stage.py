"""Run one integrated 768 trial after the two validated isolated screens.

From the main checkout run with worker-N. Rehearse first, then --check and
--submit on the same idle H100 node. The old pair launcher stays unchanged.
"""

import argparse
import hashlib
import inspect
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.openbind.profiling import combined_768 as clean
from scripts.openbind.profiling import (
    flat_bench,
    rerun,
    sampler_switch_stage,
    timeline_768,
    token_replay,
)
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace
from scripts.openbind.profiling.stack_seed_stage import replace_once

PLAN = "1331c1a0cc0b894f98dba98d05eeeaa340a344866fa1acf92dfadefeb664cbd0"
HELPERS = "b8e9ca6d8d9173264cde5209f9fa5803090edf905d6d0ac9548763076df949f3"
SRC = "c3365326778fb5d18c9b7c4d04956c5e432018099b3e1c976ca3f281db1ae425"
FLAT = "b67ff8a39c68215a895f5f5d0820272d248998d16ffdda861ddf63a277134b75"
LAUNCH = "03a52f8b713db5442311384ca4f3ad877cfba0589f830117ec5677721fc9912f"
TRIAL = "candidate-joint-tiles"


def evidence():
    proof = rerun.ROOT / "docs/research/profiling/hopper-20261228"
    require(
        rerun.sha(proof / "sampler.json") == sampler_switch_stage.PROOF
        and rerun.sha(proof / "flat.json") == FLAT
    )
    row = json.loads((proof / "flat.json").read_bytes(), object_pairs_hook=unique)
    require(row["job"] == 10358 and row["metrics"]["placement"] == [1, 8])
    flat_bench.validate(row["metrics"])
    for case in flat_bench.TASKS:
        result = row["metrics"][case]
        require(
            result["parity"]["flat"] == [0, 0, 0]
            and result["summary"]["flat"]["faster_pairs"] == 24
        )


def stage(root):
    folder = clean.stage.stage(root)
    evidence()
    source = (rerun.HERE / "latency_trial.py").read_text()
    replay = inspect.getsource(token_replay.TokenReplay).split("    def rollout(")[0]
    replay = replace_once(
        replay,
        """        if self.check:
            require(exact(result, self.call(**kwargs)), "Changed transformer output")
""",
        "",
    )
    source = replace_once(
        source,
        "from scripts.openbind.profiling.token_replay import TokenReplay",
        replay,
    )
    trial = folder / "latency_trial.py"
    compile(source, trial.name, "exec")
    with trial.open("x") as f:
        f.write(source)
    grad = folder / "flat_postclip.py"
    require(not grad.exists() and not grad.is_symlink())
    shutil.copyfile(rerun.HERE / grad.name, grad)
    require(rerun.sha(grad) == SRC)
    worker = folder / "stack_joint_pair_rank.py"
    call = "    combined_optimizer.run(path, pilot_rank, metrics, dispatch, run, role)"
    replace(
        worker,
        timeline_768.RANK,
        [
            (
                call,
                """    from scripts.openbind.profiling import latency_trial
    folder, rank, mode = role(path)
    with latency_trial.instrument(metrics, folder, rank, mode):
    """
                + call,
                1,
            )
        ],
    )
    anchor = "    from scripts.openbind.profiling import combined_optimizer"
    replace(
        folder / "stack_joint_pair.py",
        timeline_768.READER,
        [
            (timeline_768.RANK, rerun.sha(worker), 1),
            (
                'jobs=[["candidate", key, "off"] for key in reversed(KEYS)]',
                'jobs=[["candidate", KEYS[1], "off"]]',
                1,
            ),
            (
                'rerun.HERE / "combined_optimizer.py"]',
                'rerun.HERE / "combined_optimizer.py", rerun.HERE / "flat_postclip.py",'
                ' rerun.HERE / "latency_trial.py"]',
                1,
            ),
            (
                "optimizer_prefix_job=10110,",
                f'''optimizer_prefix_job=10110,
        latency_sha256="{rerun.sha(trial)}", flat_sha256="{SRC}",
        sampler_gate=10335, reduction_gate=10358,''',
                1,
            ),
            (
                "and rerun.sha(tools / ENTRY) == RANK",
                """and rerun.sha(tools / ENTRY) == RANK
        and rerun.sha(tools / "latency_trial.py") == plan["latency_sha256"]
        and rerun.sha(tools / "flat_postclip.py") == plan["flat_sha256"]""",
                1,
            ),
            (
                anchor,
                anchor
                + """
    from scripts.openbind.profiling import latency_trial
    for rank in range(8):
        path = folder / f"rank-{rank}/latency.json"
        require(path.resolve(strict=True)==path, "Linked latency receipt")
        latency_trial.validate(read(path), rank)
""",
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
    echo "Integrated Hopper trial in $PAIR_ROOT/candidate/plan"
"""
    )
    replace(folder / "run_pair.sh", LAUNCH, [(original, only, 1)])
    return folder


def command(node):
    require(re.fullmatch("worker-([0-9]|10)", node))
    return [
        sys.executable,
        "-BS",
        "rerun.py",
        "--stack-joint-pair",
        "--pairs",
        "1",
        "--experiment",
        "stack-compile",
        "--candidate-backend",
        "turbo",
        "--shared-prefetch",
        "8",
        "--turbo-runtime",
        "8399",
        "--crop",
        "768",
        "--node",
        node,
    ]


def prepare(folder, node):
    cmd = command(node)
    dry = subprocess.check_output(cmd, cwd=folder, text=True)
    plan, _ = json.JSONDecoder(object_pairs_hook=unique).raw_decode(dry)
    digest = hashlib.sha256((json.dumps(plan, indent=2) + "\n").encode()).hexdigest()
    require(
        digest == PLAN
        and plan["jobs"] == [["candidate", TRIAL, "off"]]
        and plan["manifests"]["candidate/helpers"]
        == plan["manifests"]["baseline/helpers"]
        == HELPERS
        and plan["manifests"]["candidate/core"] == clean.stage.smoke.CORE
        and plan["patch_sha256"] == clean.stage.smoke.PATCH
        and plan["tpf_joint_text"] == clean.overlap.previous.prefix.pins()
        and plan["receiver_loop"] is True
        and plan["train_seed"] == 42
        and plan["sampler_gate"] == 10335
        and plan["reduction_gate"] == 10358
        and plan["stop"] == 400
        and plan["shared_prefetch"] == 8
        and [x for x in dry.splitlines() if x.startswith("candidate candidate-")]
        == ["candidate " + TRIAL + " 100"]
    )
    return cmd, dry


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("node")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp).resolve() / "trial")
        cmd, dry = prepare(folder, args.node)
        if args.submit or args.check:
            clean.evidence()
            subprocess.run(
                [*cmd, "--submit" if args.submit else "--check"], cwd=folder, check=True
            )
        else:
            print(dry, end="")


if __name__ == "__main__":
    main()
