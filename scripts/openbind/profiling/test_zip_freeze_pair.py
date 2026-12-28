"""Verify the frozen window against both the common and specialized receipts."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import paired_blocks, rerun
from scripts.openbind.profiling import test_zip_gc_clean as base
from scripts.openbind.profiling import zip_freeze_pair as pair
from scripts.openbind.profiling import zip_freeze_rank as rank
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip_freeze_rank import example


class FreezeTest(unittest.TestCase):
    reverse = False

    @classmethod
    def setUpClass(cls):
        prepare = rerun.prepare

        def stage(*args, **kwargs):
            plan = prepare(*args, **kwargs)
            plan.update(nodes=1, per_node=8, train_seed=42)
            return pair.adapt(args[0], plan)

        with patch.object(rerun, "prepare", stage):
            base.CleanTest.setUpClass.__func__(cls)
        for trial, (attempt, _, _) in ((False, cls.sync), (True, cls.receive)):
            for idx in range(8):
                data = example(idx, trial)
                folder = attempt / f"rank-{idx}"
                write(folder / "freeze-counts.json", data)
                write(folder / "gc-counts.json", rank.validate(data, idx, trial))

    def read(self, blocks=False):
        path = (
            Path(paired_blocks.__file__)
            if blocks
            else self.root / "candidate/src" / pair.TOOLS / pair.READER
        )
        return subprocess.run(
            [sys.executable, "-BS", "-", "95001", "95002"],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src"),
            input=path.read_text(),
            capture_output=True,
            text=True,
        )

    def test_counts(self):
        result = self.read()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertIs(report["gc_freeze_384"], True)
        for key in ("control", "scheduled"):
            arm = report[key]
            self.assertEqual(arm["gen2"]["explicit"], 128)
            self.assertEqual(len(arm["gc_boundaries"]), 8)
            self.assertEqual(arm["gc_wall"]["peak_rank_rss_growth_bytes"], 0)
            self.assertAlmostEqual(
                arm["gc_wall"]["terminal_ms"], 0.0021 if key == "scheduled" else 0.002
            )
        blocks = self.read(True)
        self.assertEqual(blocks.returncode, 0, blocks.stderr)
        paired_blocks.verify(json.loads(blocks.stdout), report)

    def test_mismatch(self):
        data = self.receive[0] / "rank-4"
        for path, old, new in (
            (data / "freeze-counts.json", '"freeze": true', '"freeze": false'),
            (data / "gc-counts.json", '"scheduled": true', '"scheduled": false'),
            (data / "freeze-counts.json", '"gen2_before": 4', '"gen2_before": 40'),
            (
                self.root / "candidate/src" / pair.TOOLS / pair.HELPER,
                "import gc",
                "import gc  ",
            ),
            (self.root / "plan.json", '"gc_freeze_384": true', '"gc_freeze_384": 1'),
        ):
            with self.subTest(field=old), replaced(path, old, new):
                result = self.read()
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)
                self.assertNotIn("private", result.stderr)

    def test_cannot_restage(self):
        with self.assertRaises(ValueError):
            pair.adapt(self.root, pair.graph.read(self.root / "plan.json"))


class TrialFirstTest(FreezeTest):
    reverse = True


class DryTest(unittest.TestCase):
    def test_cli(self):
        cmd = [
            sys.executable,
            "-BS",
            rerun.__file__,
            "S01",
            "--zip-wide-12",
            "--zip-receiver-pair",
            "--pairs",
            "1",
            "--node",
            "worker-3",
            "--zip-gc-freeze",
        ]
        for flag in ([], ["--zip-gc-observe"], ["--zip-gc-schedule"]):
            self.assertEqual(
                subprocess.run(cmd + flag, capture_output=True).returncode, 2
            )
        for ordered in ([], ["--receiver-first"]):
            result = subprocess.run(
                cmd + ["--zip-gc-clean"] + ordered, capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            plan, _ = json.JSONDecoder().raw_decode(result.stdout)
            self.assertIn("Local rehearsal only", result.stdout)
            self.assertTrue(pair.check_plan(plan))
            self.assertEqual(plan["jobs"][0][1], "clean-2" if ordered else "clean-1")
