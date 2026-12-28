"""Reconcile the no-idle calculation and its source run checks."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import power_activity as power


class Activity(unittest.TestCase):
    def test_split_time(self):
        control = dict(
            tokens=1800, crop=768, ranks=8, job=1, name="test", seconds=10, activity=80
        )
        trial = dict(control, job=2, seconds=8, activity=100)
        self.assertEqual(power.split(control, trial), (25, 0, 0, 2000))
        trial.update(activity=75)
        wall, active, busy, idle = power.split(control, trial)
        self.assertEqual((wall, busy, idle), (25, 2000, 0))
        self.assertAlmostEqual(active, 100 / 3)
        for key in ("tokens", "crop", "ranks", "name", "job"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                power.split(control, dict(trial, **{key: 1}))

    def test_bounds(self):
        self.assertEqual(power.estimate(500, 100), (500, 1))
        self.assertEqual(power.estimate(525, 75), (700, 0))
        self.assertEqual(power.estimate(350, 75), (350 / 0.75, 0.5))
        # At nonzero idle power less of the total gap can be assigned to idle.
        for idle in range(0, 171, 10):
            avg = 0.75 * 480 + 0.25 * idle
            cap, share = power.estimate(avg, 75)
            self.assertGreaterEqual(cap, 480)
            self.assertLessEqual(share, 0.75 * (700 - 480) / (700 - avg))
        for args in [(0, 50), (500, 0), (450, 101), (700, 99)]:
            with self.assertRaises(ValueError):
                power.estimate(*args)

    def test_meter_consistency(self):
        root = power.card.ROOT
        record = power.card.read(root / f"{power.RECORD}.json")
        raw = record["candidate"]["telemetry"]
        for key in ("joules", "j_update", "tokens_j"):
            with (
                patch.dict(raw, {key: raw[key] * 1.02}),
                patch.object(power.card, "read", return_value=record),
                self.assertRaises(ValueError),
            ):
                power.extra(root)

    def test_groups_and_crops(self):
        runs = power.studies(power.card.ROOT)
        self.assertTrue(set(power.SHOW) - {9468} <= runs.keys())
        self.assertAlmostEqual(runs[9628]["active_share"], 0.740, places=3)
        self.assertAlmostEqual(runs[9569]["compressed"], 471, delta=0.5)
        self.assertNotIn(9468, runs)
        text = power.report()
        self.assertIn("[9468]", text)
        self.assertIn("91.4% | 11.6%", text)
        self.assertIn("+3.54% | +3.62% | +317 | +23 | -0.07 | -1.75", text)
        self.assertIn("+1.90% | +1.35% | +125 | +66 | +0.50 | +7.14", text)
        self.assertEqual(
            text.count(" → ") - 1, sum(r["crop"] == 768 for r in runs.values()) // 2
        )
        for spec in (
            power.card.DUAL,
            power.card.SEED_DUAL,
            power.card.OVERLAP,
            power.card.SEED_OVERLAP,
            power.card.REVERSE_INDEX,
            power.card.INDEX16,
            power.card.SEED_INDEX16,
            power.card.PLAIN_ADDS,
            power.card.ADDS16,
        ):
            for job in spec.jobs:
                self.assertEqual(f"[{job}]({spec.timing}.json)" in text, job in runs)
