"""Rehearse the separate source trees, ledger and bounded optimizer comparison."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import stack16_delivery as delivery
from scripts.openbind.profiling import stack16_delivery_prepare as base
from scripts.openbind.profiling import stack16_optimizer as pair
from scripts.openbind.profiling import stack16_optimizer_prepare as prep
from scripts.openbind.profiling import test_stack16_launch as launch
from scripts.openbind.profiling.test_graph_depth import replaced

REFERENCE = "profiling/repeat-XXXXXXXX/candidate/runs/compare-turbo-768-9699"
COMMAND = [*launch.ScaleLaunch.command, "--stack-16-optimizer"]


def fresh(root):
    plan = rerun.prepare(
        root,
        "suite",
        rerun.BASE,
        1,
        crop=768,
        candidate="turbo",
        turbo_runtime=8399,
        experiment="stack-compile",
        candidate_name="stack-compile",
        shared_prefetch=8,
        stack16=True,
    )
    for k in ("pairs", "seeds", "arms"):
        del plan[k]
    plan.update(
        case="candidate-scale",
        jobs=[["candidate", "candidate-scale", "off"]],
        backend="turbo",
        nodes=2,
        per_node=8,
        train_seed=42,
        parent_job=8433,
        audit_job=8432,
        stop=400,
        observe=1,
        stack16_smoke_reference=delivery.SMOKE,
    )
    base.adapt(root, plan)
    return plan


class Prepare(unittest.TestCase):
    def test_dry(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        plan = prep.adapt(root, fresh(root), REFERENCE)
        self.assertEqual(plan, json.loads((root / "plan.json").read_bytes()))
        self.assertEqual(plan["changes"], rerun.STACK_LOOP_CHANGES)
        self.assertEqual(rerun.sha(root / "candidate.patch"), rerun.LOOP_SCREEN_PATCH)
        pair.stage(root, plan)
        with (
            replaced(root / "candidate.patch", "diff --git", "diff --bad"),
            self.assertRaises(ValueError),
        ):
            pair.stage(root, plan)
        result = subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=root, capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        ids = (root / "submission/ids").read_text().splitlines()
        self.assertEqual(
            ids,
            [
                "baseline candidate-scale-compiled 100",
                "candidate candidate-scale-batched 101",
            ],
        )
        lines = (root / "submission/commands").read_text().splitlines()
        self.assertEqual(len(lines), 2)
        for index, (side, key) in enumerate(zip(pair.SIDES, pair.KEYS, strict=True)):
            attempt = Path((root / side / "plan" / key).read_text().strip())
            cmd = lines[index]
            self.assertIn(str(attempt), cmd)
            for expected in ("-N2 -n16 --ntasks-per-node=8", "-t 01:15:00", ":8"):
                self.assertIn(expected, cmd)
            self.assertEqual("afterok:100" in cmd, bool(index))
            if index:
                self.assertIn("--kill-on-invalid-dep=yes", cmd)
            script = (attempt / "job").read_text()
            self.assertEqual(
                script.count(
                    "exec python scripts/openbind/profiling/stack16_optimizer_rank.py"
                ),
                1,
            )
            self.assertEqual(
                script.count("python -m scripts.openbind.profiling.stack16_optimizer "),
                1,
            )
            self.assertNotIn("stack16_delivery_rank.py", script)
            self.assertNotIn("<<'SCALE'", script)
            subprocess.run(["bash", "-n", attempt / "job"], check=True)
        with self.assertRaises(ValueError):
            prep.adapt(root, plan, REFERENCE)

    def test_cli(self):
        clean = ["--scale-after", delivery.SMOKE, "--optimizer-after", REFERENCE]
        for options in (
            ["--scale-after", delivery.SMOKE],
            ["--candidate-smoke", "--optimizer-after", REFERENCE],
            ["--stack-16-delivery", *clean],
            [*clean, "--node", "worker-2"],
            [*clean, "--audit-job", "8431"],
            [*clean, "--parent-job", "8529"],
        ):
            with self.subTest(options=options):
                result = subprocess.run(
                    COMMAND + options, capture_output=True, text=True
                )
                self.assertEqual(result.returncode, 2, result.stderr)
        result = subprocess.run(COMMAND + clean, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Local rehearsal only", result.stdout)
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        pair.validate_plan(plan)
        self.assertEqual(plan["optimizer_smoke_reference"], REFERENCE)
