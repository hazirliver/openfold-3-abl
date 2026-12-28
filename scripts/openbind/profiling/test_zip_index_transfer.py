"""Sanity checks on units, held-out rank timings and delivery sensitivity."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import zip_index_transfer as model


class Transfer(unittest.TestCase):
    def test_bounds(self):
        for post, result in ((0, 0), (20000, 10000), (200000, 40000)):
            self.assertEqual(model.estimate(post, 40000, 2, 4, 10), result)
        self.assertEqual(model.estimate(20000, 40000, 2, 4, 30), 20000)
        self.assertEqual(model.estimate(20000, 40000, 2, 4, 8, fixed=True), 16000)
        with self.assertRaises(ValueError):
            model.estimate(20000, 40000, 5, 4, 8)

    def test_calibration(self):
        observed, direct, proxy = model.calibration()
        self.assertAlmostEqual(observed[0], 144.044, places=3)
        self.assertAlmostEqual(direct[1], 7.022, places=3)
        self.assertAlmostEqual(proxy[2], 206.537, places=3)
        with patch.object(model, "TRACE", "0" * 64), self.assertRaises(ValueError):
            model.calibration()

    def test_margins(self):
        tables, target, cases, required, delay, fixed = model.projection()
        self.assertEqual(tables, 13211 / 40)
        us, predicted = cases[1]
        self.assertAlmostEqual(us, 258.47, places=2)
        self.assertLess(fixed, target)
        self.assertTrue(predicted[0] > target > predicted[1] > predicted[2])
        self.assertTrue(required[0] < us < required[1] < required[2])
        self.assertAlmostEqual(delay, 3.42, places=2)

    def test_real_draws(self):
        data = model.prefix.qualified()
        count, rates = model.prefix.per_table(data)
        self.assertEqual(count, 10581)
        self.assertEqual([round(x, 2) for x in rates], [278.23, 277.15])
        report = model.report()
        self.assertIn("62.07 | 58.74 | 55.41 | 57.08 | 15.10", report)
        self.assertIn("61.86 | 58.53 | 55.19 | 56.89 | 14.46", report)
        with (
            patch.object(model.prefix, "RECEIPT", "0" * 64),
            self.assertRaises(ValueError),
        ):
            model.prefix.qualified()


if __name__ == "__main__":
    unittest.main()
