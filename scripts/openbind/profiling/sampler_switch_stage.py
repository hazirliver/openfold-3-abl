"""Measure 90 real graph updates in each arm, with complementary controls.

The token graph has to pass the 10335 gate on five full sampler updates.
This is a randomized crossover diagnostic. Do not pool it with clean runs.
"""

import argparse
import inspect
import json
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import combined_768 as clean
from scripts.openbind.profiling import rerun, timeline_768, token_replay
from scripts.openbind.profiling.hopper_checks import require
from scripts.openbind.profiling.snapshot_edits import replace
from scripts.openbind.profiling.stack_seed_stage import replace_once

PROOF = "4daabe74a12964a3b9a3db8f4b8c8e266f7ee7c04a820ee584b5b1a0647b4ac9"
PLAN = "2a1bbe9fa277a00bef7d7252eb974ea715d165ecc69ec427bc376374ebba783f"
HELPERS = "5991de5e565cbe5665ba44ed8e96df6882af28e698718356661a47b4fb420d75"


def stage(root):
    folder = clean.stage.stage(root)
    source = (rerun.HERE / "sampler_switch.py").read_text()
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
    module = folder / "sampler_switch.py"
    compile(source, module.name, "exec")
    with module.open("x") as out:
        out.write(source)
    worker = folder / "stack_joint_pair_rank.py"
    call = "    combined_optimizer.run(path, pilot_rank, metrics, dispatch, run, role)"
    replace(
        worker,
        timeline_768.RANK,
        [
            (
                call,
                """    from scripts.openbind.profiling import sampler_switch
    folder, rank, mode = role(path)
    with sampler_switch.instrument(metrics, folder, rank, mode):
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
                'rerun.HERE / "combined_optimizer.py"]',
                'rerun.HERE / "combined_optimizer.py", '
                'rerun.HERE / "sampler_switch.py"]',
                1,
            ),
            (
                "optimizer_prefix_job=10110,",
                f'''optimizer_prefix_job=10110,
        sampler_switch_sha256="{rerun.sha(module)}", sampler_gate=10335,''',
                1,
            ),
            (
                "and rerun.sha(tools / ENTRY) == RANK",
                """and rerun.sha(tools / ENTRY) == RANK
        and rerun.sha(tools / "sampler_switch.py") == plan["sampler_switch_sha256"]""",
                1,
            ),
            (
                anchor,
                anchor
                + """
    from scripts.openbind.profiling import sampler_switch
    for rank in range(8):
        path = folder / f"rank-{rank}/sampler-switch.json"
        require(path.resolve(strict=True)==path, "Linked crossover receipt")
        sampler_switch.validate(read(path), rank, mode)
""",
                1,
            ),
        ],
    )
    return folder


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("node")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    args = cli.parse_args()
    proof = rerun.ROOT / "docs/research/profiling/hopper-20261228/sampler.json"
    require(rerun.sha(proof) == PROOF)
    data = json.loads(proof.read_bytes())
    require(data["job"] == 10335 and len(data["rows"]) == 40)
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp).resolve() / "trial")
        with patch.multiple(clean, HELPERS=HELPERS, PLAN=PLAN):
            cmd, dry, plan = clean.prepare(folder, args.node)
        require(plan["sampler_gate"] == 10335 and PLAN != clean.PLAN)
        if args.submit or args.check:
            clean.evidence()
            subprocess.run(
                [*cmd, "--submit" if args.submit else "--check"], cwd=folder, check=True
            )
        else:
            print(dry, end="")


if __name__ == "__main__":
    main()
