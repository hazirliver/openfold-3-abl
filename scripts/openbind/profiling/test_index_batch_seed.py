"""Rehearse both archived indexing snapshots locally, without any jobs."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_batch_seed as timing
from scripts.openbind.profiling import rerun


class IndexSeed(unittest.TestCase):
    def test_rehearsal(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        plan = timing.build(root)
        self.assertEqual(plan["train_seed"], 43)
        self.assertNotIn("receiver_loop", plan)
        self.assertEqual(plan["manifests"]["baseline/core"], rerun.PHASE_CORE)
        self.assertEqual(plan["manifests"]["candidate/core"], timing.trial.live.CORE)
        self.assertEqual(plan["patch_sha256"], timing.trial.PATCH)
        self.assertEqual(plan["stack_index_reference"], timing.original.SMOKE)
        for side in timing.trial.old.SIDES:
            tools = root / side / "src" / timing.seed.TOOLS
            self.assertEqual(
                (tools / "stack_placement.py").read_bytes(),
                (rerun.HERE / "stack_placement.py").read_bytes(),
            )
            current = (tools / "stack_seed_placement.py").read_text()
            self.assertIn("audit-9635", current)
            self.assertIn("data_seed=43", current)
            self.assertNotIn("8051", current)
            self.assertIn(
                "stack_index_seed_pair._dispatch(plan, key, run)",
                (tools / timing.trial.READER).read_text(),
            )
            self.assertIn(
                'OF3_TRAIN_SEED="43"', (tools / timing.trial.RANK).read_text()
            )
            self.assertIn(
                "profiling.stack_index_seed_pair ", (tools / "launch.sh").read_text()
            )
        # Alter only the candidate's checks. The baseline reader must refuse
        # the entire timing campaign before allowing either arm.
        with (tools / timing.trial.RANK).open("a") as handle:
            handle.write("\n")
        result = subprocess.run(
            [sys.executable, "-BS", "-c", timing.VERIFY],
            cwd=root,
            env={"PYTHONPATH": "baseline/src"},
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ValueError", result.stderr)

    def test_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for field in ("PANEL", "DIGEST"):
                with (
                    self.subTest(field),
                    patch.object(timing, field, "0" * 64),
                    self.assertRaises(ValueError),
                ):
                    timing.build(root)
                self.assertEqual(list(root.iterdir()), [])

    def test_bad_staging_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for parent, digest in (
                (9635, timing.DIGEST),
                (9662.0, timing.DIGEST),
                (9662, timing.DIGEST + "0"),
            ):
                with self.assertRaises(ValueError):
                    timing._stage(root, parent, digest)
            (root / "preexisting").touch()
            with self.assertRaises(ValueError):
                timing._stage(root, timing.PARENT, timing.DIGEST)

    def test_bad_placement(self):
        for worker, mode in (("worker-11", "dry"), ("worker-0", "other")):
            with self.assertRaises(ValueError):
                timing.run(worker, mode)
