"""Reconcile six saved endpoints and test fail-closed interval diagnostics."""

import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import stack_seed_drift as drift


class Drift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = drift.card.read(drift.card.ROOT / "stack-seed43-drift.json")

    def test_differences_before_reduction(self):
        zero = [0.0] * 1600
        ref = zero, zero, [0.0] * 200, set()
        rows = drift.differences(ref, ref)
        self.assertIsNone(drift.first(rows, 0))
        self.assertIsNone(drift.first(rows, 4))
        losses = zero.copy()
        losses[8:10] = [0.0001, -0.0001]
        norms = zero.copy()
        norms[-1] = 12.0
        rows = drift.differences(ref, (norms, losses, ref[2], {1599}))
        drift._rows(rows)
        self.assertEqual(rows[1][:7], [2, 0, 0, 0, 0, 0.0, 0.000025])
        self.assertEqual(drift.first(rows, 0), 202)
        self.assertIsNone(drift.first(rows, 1))
        self.assertEqual(drift.first(rows, 4), 400)
        self.assertEqual(rows[-1][7:9], [1.5, 1.25])

    def test_archived(self):
        text = drift.report(self.record)
        self.assertIn("9836 → 9837 | 201 | 202 | 201 | 201 | 247", text)
        self.assertIn("0.004761–0.005501", text)
        self.assertIn("Update 209 contributed 66.0%", text)
        self.assertNotIn("pdb_id", json.dumps(self.record))
        self.assertEqual(len(self.record["pairs"]), 8)

    def test_reconcile_without_pinned_digest(self):
        for fn in (
            lambda d: d.update(parent=8051),
            lambda d: d.update(raw=[]),
            lambda d: d["columns"].reverse(),
            lambda d: d["pairs"][0]["jobs"].reverse(),
            lambda d: d["pairs"][3]["rows"].pop(),
            lambda d: d["pairs"][3]["rows"][0].__setitem__(0, True),
            lambda d: d["pairs"][4]["rows"][4].__setitem__(6, float("nan")),
            lambda d: d["pairs"][6]["rows"][10].__setitem__(4, 1),
            lambda d: d["pairs"][3]["rows"][0].__setitem__(5, 0.0),
            lambda d: d["pairs"][3]["rows"][4].__setitem__(11, 19.0),
        ):
            data = copy.deepcopy(self.record)
            fn(data)
            with self.assertRaises(ValueError):
                drift.reconcile(data)

    def test_cross_pair_alignment(self):
        data = copy.deepcopy(self.record)
        # Reordering two updates within a window keeps the pair aggregates
        # but breaks simultaneous signed differences against other controls.
        rows = data["pairs"][2]["rows"]
        rows[101], rows[103] = rows[103], rows[101]
        with self.assertRaises(ValueError):
            drift.reconcile(data)
        rows[101], rows[103] = rows[103], rows[101]
        rows = data["pairs"][-1]["rows"]
        rows[101], rows[103] = rows[103], rows[101]
        drift.reconcile(data)
        with self.assertRaises(ValueError):
            drift.validate(data)

    def test_private_readers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "run").mkdir()
            item = ("run", (), (), "print(1)", drift.digest(1))
            drift.verify_campaigns(root, [item])
            for source in ["print(2)", "raise ValueError('changed')"]:
                with self.assertRaises(ValueError):
                    drift.verify_campaigns(root, [(*item[:3], source, item[4])])
        with patch.object(drift, "sources", return_value=[]):
            script = drift.emit()
        compile(script, "worker", "exec")
        run = subprocess.run(
            [drift.sys.executable, "-BS", "-"],
            input=script,
            text=True,
            capture_output=True,
            timeout=20,
        )
        self.assertNotEqual(run.returncode, 0)
        self.assertEqual(run.stdout, "")
        self.assertNotIn("Traceback", run.stderr)
        self.assertIn("Seed comparison failed", run.stderr)
