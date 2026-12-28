"""Check both addition and projection pairs in isolated snapshots."""

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from functools import partial
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import stack_adds_pair as pair
from scripts.openbind.profiling.stack_adds_pair_prepare import (
    LOOP_READER,
    STOCK_READER,
    adapt,
)
from scripts.openbind.profiling.test_graph_depth import write
from scripts.openbind.profiling.test_stack_adds_pair import arm, prepare
from scripts.openbind.profiling.test_stack_placement_reader import campaign


class PrepareTest(unittest.TestCase):
    def setUp(self):
        self.stage = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = self.stage / "profiling/private"
        self.plan = prepare(self.root, receiver_pair=True)
        self.plan.update(nodes=1, per_node=8, train_seed=42)

    def test_dry_and_postcheck(self):
        self._dry_and_postcheck(pair, adapt, arm)
        self._pins(STOCK_READER, pair.RANK)

    def _pins(self, reader, rank):
        for side in ("baseline", "candidate"):
            folder = self.root / side / "src/scripts/openbind/profiling"
            self.assertEqual(rerun.sha(folder / "stack_adds_pair.py"), reader)
            self.assertEqual(rerun.sha(folder / pair.ENTRY), rank)
        self.assertEqual(rerun.sha(rerun.HERE / pair.ENTRY), pair.RANK)

    def test_batched_dry_and_postcheck(self):
        self.root = self.stage / "profiling/batched"
        self.plan = prepare(self.root, receiver_pair=True, receiver_loop=True)
        self.plan.update(nodes=1, per_node=8, train_seed=42)
        self._dry_and_postcheck(pair, adapt, partial(arm, loop=True))
        self._pins(LOOP_READER, pair.LOOP_RANK)
        self.assertEqual(self.plan["patch_sha256"], rerun.STACK_LOOP_PATCH)
        self.assertEqual(
            self.plan["manifests"]["candidate/core"], rerun.STACK_LOOP_CORE
        )
        self.assertIn(rerun.PHASE_CORE, rerun.graph_probe_check(self.plan))

    def test_head_dry_and_postcheck(self):
        from scripts.openbind.profiling import stack_head_pair
        from scripts.openbind.profiling.stack_adds_pair_prepare import adapt_head
        from scripts.openbind.profiling.test_stack_head_pair import arm as head_arm

        self._dry_and_postcheck(stack_head_pair, adapt_head, head_arm)

    def _dry_and_postcheck(self, module, prepare_pair, fixture):
        root, plan = self.root, self.plan
        patch = plan["patch_sha256"]
        core = plan["manifests"]["candidate/core"]
        prepare_pair(root, plan)
        self.assertEqual(plan["patch_sha256"], patch)
        self.assertEqual(plan["manifests"]["candidate/core"], core)
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=root, check=True, capture_output=True
        )
        commands = (root / "submission/commands").read_text().splitlines()
        self.assertEqual(len(commands), 2)
        self.assertNotIn("--dependency", commands[0])
        self.assertIn("--dependency=afterok:100", commands[1])
        self.assertIn("--kill-on-invalid-dep=yes", commands[1])
        scripts = [
            (compare_runs.attempt(root, "candidate", key) / "job").read_text()
            for key in module.KEYS
        ]
        stage = self.stage
        (stage / "env").mkdir()
        (stage / "env/runtime-8399.sha256").write_text("d" * 64)
        (stage / "pilot.sha256").write_text("private")
        parent = stage / "runs/parent-cueq-384-8051"
        parent.mkdir(parents=True)
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256="a" * 64),
        )
        ref = campaign((self.stage / rerun.PHASE_PROBE_REFERENCE).parents[2], 9310, 5)
        for key, command, script, job in zip(
            module.KEYS, commands, scripts, (9600, 9601), strict=True
        ):
            self.assertIn("-N1 -n8 --ntasks-per-node=8", command)
            self.assertIn("01:00:00", command)
            self.assertEqual(
                script.count(f"exec python scripts/openbind/profiling/{module.ENTRY}"),
                1,
            )
            self.assertNotIn("trace_rank.py", script)
            blocks = re.findall(
                r"""python - "\$run" <<'(\w+)'\n(.*?)\n\1\n""", script, re.S
            )
            (code,) = [
                block
                for _, block in blocks
                if "stack_adds_pair.coverage" in block
                and "stack_head_pair.coverage" in block
            ]
            attempt, run = fixture(root, ref, key, job, 4)
            result = subprocess.run(
                [sys.executable, "-BS", "-", str(run)],
                cwd=root,
                env=dict(
                    os.environ,
                    PYTHONPATH="candidate/src",
                    PAIR_ROOT=str(root),
                    ATTEMPT=str(attempt),
                    RUN_KEY=key,
                    STAGE=str(self.stage),
                ),
                input=code,
                text=True,
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_rejects_used_snapshot(self):
        (self.root / "candidate/runs/previous").mkdir()
        with self.assertRaises(ValueError):
            adapt(self.root, self.plan)

    def test_rejects_modified_snapshot(self):
        (
            self.root / "candidate/src/scripts/openbind/profiling/queue_thread.py"
        ).write_text("changed")
        with self.assertRaises(ValueError):
            adapt(self.root, self.plan)

    def test_cli_requires_single_isolated_arm_pair(self):
        command = [
            sys.executable,
            "-BS",
            rerun.__file__,
            "--stack-adds-pair",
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
        ]
        for extra in (
            [],
            ["--node", "worker-11"],
            ["--node", "worker-1", "--receiver-loop", "--stack-head-pair"],
            ["--node", "worker-1", "--receiver-loop", "--receiver-pair"],
            ["--node", "worker-0", "--stack-optimizer-pair"],
            ["--node", "worker-0", "--pairs", "2"],
        ):
            with self.subTest(extra=extra):
                result = subprocess.run(command + extra, capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn("error:", result.stderr)
        dry = subprocess.run(
            [*command, "--node", "worker-1", "--receiver-loop"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("Local rehearsal only.", dry.stdout)
        plan, _ = json.JSONDecoder().raw_decode(dry.stdout)
        pair.validate_plan(plan)
        self.assertIs(plan["receiver_loop"], True)
        self.assertEqual(plan["adds_rank_sha256"], pair.LOOP_RANK)
