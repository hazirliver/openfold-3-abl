"""Timing arithmetic, data alignment and the pinned training comparisons."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import tpf_overlap_transfer as model


class Transfer(unittest.TestCase):
    def test_threshold(self):
        # Saving exactly the required amount leaves a 1% improvement.
        for charge in (0, 9.299, 17.543):
            needed = model.Budget(2151, 0, 0).required_ms(charge)
            b = model.Budget(2151, needed, needed)
            self.assertAlmostEqual(b.allowance(), charge)
            self.assertAlmostEqual(b.allowance(True), charge - 1 - 1 / 1.01)
            self.assertAlmostEqual(2151 / (2151 + charge - 0.18 * needed), 1.01)

    def test_slowdown_and_omission(self):
        b = model.Budget(2151, 220, 200)
        self.assertAlmostEqual(b.allowance(True), 2150 / 1.01 - 2152 + 36)
        self.assertLess(model.Budget(2151, 80, 60).allowance(), 0)

    def test_net_cost(self):
        b = model.Budget(2151, 250, 220)
        rows = [
            dict(allocation_s=2300, timed_s=1810.0),
            dict(allocation_s=2269, timed_s=1765.0),
        ]
        self.assertAlmostEqual(model.outside_change(rows, b), 14.0)
        rows[1]["allocation_s"] = 2250
        self.assertAlmostEqual(model.outside_change(rows, b), -5.0)
        with self.assertRaises(ValueError):
            model.outside_change(rows[::-1], b)

    def test_mismatched_tokens(self):
        pairs = [(810930, 2151, {}), (820614, 2809, {})]
        with (
            patch.object(model, "read_pair", side_effect=pairs),
            self.assertRaises(ValueError),
        ):
            model.budget(model.card.DUAL, 42, None)

    def test_fractional_transfer(self):
        b = model.Budget(2151, 250, 220)
        self.assertAlmostEqual(model.projected_gain(b, 22.5, 0.5), 0)
        self.assertAlmostEqual(model.projected_gain(b, b.allowance(), 1), 1)
        self.assertLess(model.projected_gain(b, 23, 0.5), 0)
        for fraction in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                model.projected_gain(b, 0, fraction)

    def test_archive(self):
        text = model.report()
        for phrase in (
            "219.48 | 200.79 | 18.21 | 12.85 | +0.67 | +8.91",
            "280.03 | 266.04 | 28.77 | 24.26 | +11.23 | +19.47",
            "215.78 and 217.65 ms",
        ):
            self.assertIn(phrase, text)
