"""One additional 768 arm on the same boards after the isolated stack checks.

Use worker-N for a local preview. With --check or --submit, first verify
the 10397 training receipt on the controller and require the same node.
"""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import gate_stack, rerun
from scripts.openbind.profiling import latency_stage as base
from scripts.openbind.profiling.hopper_checks import require, unique
from scripts.openbind.profiling.snapshot_edits import replace

PLAN = "7b8b158e62bc6b3f4ff13ea81f6342353c2290370600b644ee541384f71ca95c"
HELPERS = "3c9306f6df7e98bf40e02e44afcf4b9b0d185de69ac76cb0bc606e9e03eb14bf"
TRIAL = "5b86c01deb1b95677a00e849666931fad5466a596cf3b28ea36adc60a06ca784"
EVIDENCE = "11ac562a57c470edbb75dbd111481b6806ce886e9633bfb4ea64f3495760f696"


def stage(root):
    path = rerun.ROOT / "docs/research/profiling/hopper-20261228/gated.json"
    require(path.resolve(strict=True) == path and rerun.sha(path) == EVIDENCE)
    record = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(
        record["job_id"] == 10456 and record["summary"]["gate"]["faster_pairs"] >= 10
    )
    require(record["summary"]["gate"]["saved_ms"] > 0)
    gate_stack.validate(record)
    folder = base.stage(root)
    for name in ("live_gate.py", "gate_precise.py"):
        src, dst = rerun.HERE / name, folder / name
        require(
            src.resolve(strict=True) == src
            and not dst.exists()
            and not dst.is_symlink()
        )
        shutil.copyfile(src, dst)
    require(rerun.sha(folder / "gate_precise.py") == gate_stack.GATE)
    trial = folder / "latency_trial.py"
    replace(
        trial,
        TRIAL,
        [
            (
                "from scripts.openbind.profiling.graph_depth import require",
                "from scripts.openbind.profiling.graph_depth import require\n"
                "from scripts.openbind.profiling import live_gate",
                1,
            ),
            (
                '    require(len(row["updates"]) == 200, "Incomplete training")',
                '    require(len(row["updates"]) == 200, "Incomplete training")\n'
                '    live_gate.validate(row["gates"])',
                1,
            ),
            ("    checked = 0", "    checked = 0\n    gates = []", 1),
            (
                "            sampler = pl_module.model.sample_diffusion",
                "            self.gate_end = live_gate.install("
                "stack, pl_module.model, gates)\n"
                "            sampler = pl_module.model.sample_diffusion",
                1,
            ),
            (
                "            step += 1",
                "            self.gate_end(step)\n            step += 1",
                1,
            ),
            (
                "        updates=updates,",
                "        updates=updates,\n        gates=gates,",
                1,
            ),
        ],
    )
    reader = folder / "stack_joint_pair.py"
    replace(
        reader,
        rerun.sha(reader),
        [
            (TRIAL, rerun.sha(trial), 1),
            (
                'rerun.HERE / "latency_trial.py"]',
                'rerun.HERE / "latency_trial.py", rerun.HERE / "gate_precise.py", '
                'rerun.HERE / "live_gate.py"]',
                1,
            ),
            (
                "sampler_gate=10335, reduction_gate=10358,",
                "sampler_gate=10335, reduction_gate=10358, activation_gate=10456,\n"
                f'        gate_kernel="{gate_stack.GATE}", '
                f'gate_runner="{rerun.sha(folder / "live_gate.py")}",',
                1,
            ),
            (
                'and rerun.sha(tools / "latency_trial.py") == plan["latency_sha256"]',
                'and rerun.sha(tools / "latency_trial.py") == plan["latency_sha256"]\n'
                '        and rerun.sha(tools / "live_gate.py") == plan["gate_runner"]\n'
                '        and rerun.sha(tools / "gate_precise.py") '
                '== plan["gate_kernel"]',
                1,
            ),
        ],
    )
    return folder


def prepare(folder, node):
    with patch.multiple(base, PLAN=PLAN, HELPERS=HELPERS):
        cmd, dry = base.prepare(folder, node)
    plan, _ = json.JSONDecoder(object_pairs_hook=unique).raw_decode(dry)
    require(plan["activation_gate"] == 10456 and plan["gate_kernel"] == gate_stack.GATE)
    return cmd, dry


def wait_idle(node):
    """Wait after the expensive local checks. The launcher rechecks placement."""
    host = os.environ["OF3_HOST"]
    require(node in ("worker-3", "worker-6") and host and not host.startswith("-"))
    script = """
set -euo pipefail
for i in {1..30}; do
    if sinfo -p main -N -h -t idle -o '%N' | grep -Fxq "$1"; then
        pending=$(squeue -ah -t PENDING -w "$1" -o %i)
        [[ -n "$pending" ]] || exit 0
    fi
    sleep 15
done
exit 12
"""
    subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            host,
            "bash",
            "-s",
            "--",
            node,
        ],
        input=script,
        text=True,
        check=True,
        timeout=480,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("node")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    cli.add_argument("--wait-idle", action="store_true")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp).resolve() / "trial")
        cmd, dry = prepare(folder, args.node)
        if not args.check and not args.submit:
            print(dry, end="")
            return
        base.clean.evidence()
        path = rerun.ROOT / "docs/research/profiling/hopper-20261228/integrated.json"
        record = json.loads(path.read_bytes(), object_pairs_hook=unique)
        require(
            record["plan_sha256"] == base.PLAN
            and record["checked_calls"] == 800
            and record["reduction_comparisons"] == 160
        )
        require(args.node == "worker-6")
        if args.wait_idle:
            wait_idle(args.node)
        subprocess.run(
            [*cmd, "--submit" if args.submit else "--check"], cwd=folder, check=True
        )


if __name__ == "__main__":
    main()
