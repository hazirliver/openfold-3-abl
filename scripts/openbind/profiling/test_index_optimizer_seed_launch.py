"""Validate the final isolated launch and dependency without contacting Slurm."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_optimizer_seed_launch as run
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.test_graph_depth import replaced


class Launch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.root = Path(tmp).resolve()
        cls.plan = run.build(cls.root)
        cls.script = run.launcher()
        subprocess.run(
            [
                "bash",
                "-c",
                cls.script,
                str(run.template.SCRIPT),
                "dry",
                "worker-6",
                tmp,
            ],
            env={"PATH": os.environ["PATH"], "PYTHONDONTWRITEBYTECODE": "1"},
            check=True,
            stdout=subprocess.PIPE,
        )

    def test_launch(self):
        self.assertEqual(run.verify(self.root), self.plan)
        self.assertEqual(
            run.stage.dry._ledger(self.root),
            ["candidate candidate-batched 100", "baseline candidate-compiled 101"],
        )
        self.assertEqual(self.plan["jobs"], run.stage.dry.ORDER)
        self.assertEqual(self.plan["train_seed"], 43)
        self.assertIn("import stack_optimizer_pair as s", self.script)
        self.assertIn("s.preflight(root,root.parents[1])", self.script)
        self.assertIn(
            "^(baseline candidate-compiled|candidate candidate-batched)", self.script
        )
        self.assertIn("stack_seed_parent.sh", self.script)
        self.assertEqual(self.script.count('check_worker "$3"'), 2)
        self.assertIn(run.SNAPSHOT, self.script)
        self.assertIn(run.template.DIGEST, self.script)
        self.assertEqual(self.script.count("run_pair.sh submit"), 1)
        subprocess.run(["bash", "-n", "-c", self.script], check=True)

    def test_isolated_worker_guard(self):
        # A stand-in on an otherwise empty PATH must never actually be called.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cmd = folder / "sbatch"
            cmd.write_text("#!/bin/sh\nexit 9\n")
            cmd.chmod(0o700)
            env = dict(
                PATH=tmp,
                STAGE=tmp,
                PAIR_ROOT=tmp + "/profiling/repeat-abcdefgh",
                PARENT="parent-cueq-384-9662",
                AUDIT_384="audit-9634",
                AUDIT_768="audit-9635",
                RUNTIME="8399",
                node="worker-6",
            )
            for bad in (
                {},
                dict(node="worker-11"),
                dict(node="dry"),
                dict(PARENT="parent-cueq-384-8051"),
                dict(RUNTIME="0"),
                dict(AUDIT_384="audit-9635"),
                dict(AUDIT_768="audit-8050"),
                dict(PAIR_ROOT=tmp),
                dict(PATH=""),
            ):
                with self.subTest(bad=bad):
                    result = subprocess.run(
                        ["/bin/bash", "-euc", run.LIVE_NODE],
                        env=env | bad,
                        capture_output=True,
                    )
                    self.assertEqual(result.returncode == 0, not bad)

    def test_tamper(self):
        for side in ("baseline", "candidate"):
            root = self.root / side
            path = root / "src" / run.seed.TOOLS / "launch.sh"
            with (
                replaced(path, "audit-9635", "audit-9999"),
                self.assertRaises(ValueError),
            ):
                run.verify(self.root)
        with (
            replaced(self.root / "run_pair.sh", "$node =~", "$node ="),
            self.assertRaises(ValueError),
        ):
            run.verify(self.root)
        self.assertEqual(rerun.sha(self.root / "plan.json"), run.PLAN)

    def test_no_implicit_submission(self):
        with patch.object(run.subprocess, "run") as calls:
            for worker, mode in [
                ("worker-1", "auto"),
                ("worker-11", "check"),
                ("", "submit"),
                ("worker-1\n", "submit"),
            ]:
                with self.assertRaises(ValueError):
                    run.run(worker, mode)
            calls.assert_not_called()
