"""Verify rank reselection with both gains and adverse timing changes."""

import copy
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import index_batch_compare as compare


class Timing(unittest.TestCase):
    def test_sharing(self):
        heights = [list(range(1, 9))] * 24
        steps = [
            dict(step=i, host=dict(offset_ns=[-600_000_000] * 7 + [0]))
            for i in range(221, 245)
        ]
        result = compare.sharing(steps, heights, "host")
        self.assertEqual(result["hits"], 24)
        self.assertEqual(result["gain"], 150)
        self.assertEqual(result["gap"], 525)
        self.assertAlmostEqual(result["budget"], 100)
        heights[0] = heights[0][::-1]
        result = compare.sharing(steps, heights, "host")
        self.assertEqual(result["faster"], 23)
        self.assertEqual(result["high"], 150)
        self.assertAlmostEqual(result["gain"], (23 * 150 - 250) / 24)
        self.assertAlmostEqual(result["low"], (22 * 150 - 250) / 23)
        with self.assertRaises(ValueError):
            compare.sharing(steps[::-1], heights, "host")

    def test_residual(self):
        root = compare.rerun.ROOT / "docs/research/profiling/hopper-20261225"
        data = compare.json.loads(
            (root / "group-index-batch-768-clock.json").read_bytes()
        )
        table = compare.balance_report(data, 9723)
        for axis in ("host", "stream"):
            self.assertIn(f"9718 | {axis} | 544.5 | 255.0", table)
            self.assertIn(f"9723 | {axis} | 508.7 | 40.6", table)
        self.assertEqual(table.count("20/24 | +95.5 | 18/24"), 2)
        data["sensitivity"]["steps"][0]["stream"]["offset_ns"][0] = 1
        with self.assertRaises(ValueError):
            compare.balance_report(data, 9723)

    def test_four_way_screen(self):
        control = compare.reference()
        data = copy.deepcopy(control)
        data.update(
            job=9723,
            coverage=dict(
                batch_calls=1, batch_groups=8, batch_tables=9, batch_fallbacks=1
            ),
        )
        for row in control["sensitivity"]["steps"]:
            for axis in ("host", "stream"):
                for span in ("index_call_ns", "post_rollout_ns"):
                    row[axis][span] = [n + 100_000_000 for n in row[axis][span]]
        with (
            patch.object(compare, "reference", return_value=control),
            patch.object(compare.batch, "validate", return_value=data),
        ):
            self.assertIn("clear the 100 ms", compare.report(data, 9723))
            for axis in ("host", "stream"):
                for span in ("index_call_ns", "post_rollout_ns"):
                    with self.subTest(axis=axis, span=span):
                        trial = copy.deepcopy(data["sensitivity"]["steps"])
                        for row in trial:
                            row[axis][span] = [n + 1000 for n in row[axis][span]]
                        with patch.dict(data["sensitivity"], steps=trial):
                            self.assertIn("Hold the full", compare.report(data, 9723))
            with patch.dict(data["coverage"], batch_groups=0):
                self.assertIn("Hold the full", compare.report(data, 9723))
        with self.assertRaises(ValueError):
            compare.report(data, 9723)

    def test_measured_control(self):
        rows = compare.reference()["sensitivity"]["steps"]
        for axis in ("host", "stream"):
            z = compare.estimate(rows, rows, "index_call", axis)
            self.assertEqual(z, dict(fixed=0, mean=0, median=0, wins=0, changes=0))
            with self.assertRaises(ValueError):
                compare.estimate(rows, rows[1:], "index_call", axis)
            with self.assertRaises(ValueError):
                compare.estimate(rows, rows[:-1], "index_call", axis)

    def test_overlapping_critical_ranks(self):
        rows = [
            dict(
                step=step,
                host=dict(
                    offset_ns=[0, -5_000_000] + [-200_000_000] * 6,
                    post_rollout_ns=[120_000_000] * 8,
                ),
            )
            for step in range(221, 245)
        ]
        trial = copy.deepcopy(rows)
        for row in trial:
            row["host"]["post_rollout_ns"][0] -= 100_000_000
        data = compare.estimate(rows, trial, "post_rollout", "host")
        self.assertEqual(data, dict(fixed=100, mean=5, median=5, wins=24, changes=24))
        for row in trial:
            row["host"]["post_rollout_ns"][1] += 25_000_000
        data = compare.estimate(rows, trial, "post_rollout", "host")
        self.assertEqual(
            data, dict(fixed=100, mean=-20, median=-20, wins=0, changes=24)
        )
