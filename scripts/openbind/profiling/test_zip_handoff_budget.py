"""Recompute the handoff budget and test how candidate leads survive a wrap."""

import copy
import json
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import zip_handoff_budget as budget


class HandoffBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = budget.analyze()

    def test_allocation_target(self):
        d = self.data
        self.assertEqual([r["job"] for r in d["controls"]], [9528, 9569])
        self.assertEqual((d["source_job"], d["anchor_job"]), (9595, 9240))
        self.assertEqual(d["warmup_credit_s"], 0)
        self.assertAlmostEqual(d["linear_s"], 180 * 0.10027991713108099)
        self.assertAlmostEqual(d["target_s"], 1037 / 101)
        cost = 1037 - d["linear_s"]
        self.assertAlmostEqual(1037 / (cost + d["budget_s"]), 1.01)
        self.assertAlmostEqual(1036 / (cost + d["budget_with_rounding_s"] + 1), 1.01)
        self.assertEqual(d["launcher_s"], [23, 22])
        self.assertEqual([round(s) for s in d["pre_epoch_s"]], [99, 100])
        self.assertEqual([round(s) for s in d["producer_process_s"]], [73, 69, 70])

    def test_measured_queue(self):
        d = self.data
        self.assertEqual(d["late_steps"], [260, 261, 264])
        self.assertEqual(d["offsets"], 109)
        runs = d["sensitivity"]
        self.assertEqual([r["below_target"] for r in runs], [78, 65, 0])
        self.assertEqual(
            [round(r["median_s"], 3) for r in runs], [6.988, 8.942, 28.691]
        )
        self.assertAlmostEqual(runs[0]["first_s"], 5.168234247377209)
        self.assertLess(runs[0]["maximum_s"], d["linear_s"])
        text = budget.report(json.loads(json.dumps(d, allow_nan=False)))
        for expected in ("7.783 s", "5.793 s", "78/109", "hypothetical", "zero warmup"):
            self.assertIn(expected, text)

    def test_no_reset_between_cycles(self):
        # A saves 9 ms but is late. B saves 1 ms and is ready well in advance.
        # A,B,A ends at 9 ms with fixed readiness, 14 ms with half the lead
        # carried over, and 19 ms with full lead. B,A,B ends at 10, 10.5, 11.
        rank = [384, 99_000_000, 20_000_000, 30_000_000]
        rows = [[[*rank, 1]], [[*rank, -100_000_000]]]
        runs = budget.rotations(rows, [[4401], [1467]], {"normalized_ms": 9}, 0.01, 3)
        self.assertEqual([r["first_s"] for r in runs], [0.009, 0.014, 0.019])
        self.assertEqual([r["below_target"] for r in runs], [1, 0, 0])
        self.assertAlmostEqual(runs[1]["minimum_s"], 0.0105)
        with self.assertRaises(ValueError):
            budget.rotations(rows, [[4401]], {"normalized_ms": 9}, 0.01)

    def test_wrong_clock_or_ledger(self):
        folder = budget.ROOT / "hopper-20261225"
        source = budget.phase.load
        path = folder / "scorecard-allocations.json"
        ledger = source(path)
        for mutate in (
            lambda jobs, r: jobs.append(r),
            lambda jobs, r: jobs.remove(r),
            lambda jobs, r: r.update(elapsed_s=1036),
            lambda jobs, r: r.update(elapsed_s=1037.0),
            lambda jobs, r: r.update(ranks=16),
        ):
            edited = copy.deepcopy(ledger)
            jobs = edited["jobs"]
            mutate(jobs, next(r for r in jobs if r["job"] == 9528))
            with (
                patch.object(budget.phase, "load", return_value=edited),
                self.assertRaises(ValueError),
            ):
                budget.controls(folder)
        with patch.object(budget, "SIZE", "0" * 64), self.assertRaises(ValueError):
            budget.analyze()
