"""Check the backward size estimate against archived and synthetic timings."""

import unittest
from copy import deepcopy

from scripts.openbind.profiling import index_backward_size as size


class Size(unittest.TestCase):
    def test_advance_reselects_rank(self):
        offsets = [0, -2_000_000] + [-40_000_000] * 6
        heights = [4, 1] + [3] * 6
        self.assertEqual(size.advance(offsets, heights, 1, 1), 3)
        self.assertEqual(size.advance(offsets, heights, 0, 1), 2)
        self.assertEqual(size.advance(offsets, [4] * 8, 0, 1), 0)
        self.assertEqual(size.advance(offsets, [4] * 8, 1, 0), 16)
        for bad in (offsets[1:], [-1] * 8, [False] * 8):
            with self.assertRaises(ValueError):
                size.advance(bad, heights, 1, 1)

    def test_holdout_discards_calibration_and_common_time(self):
        self.assertEqual(len(size.HOLD), 18)
        self.assertFalse(set(size.TRAIN) & set(size.HOLD))
        rows = [None] * 24
        h = {}
        for step in size.HOLD:
            h[step] = list(range(1, 9))
            rows[step - 221] = [(step * 4 + x**2 + 2 * x) * 10**6 for x in h[step]]
        q, both, extra = size.errors(h, rows, 1, 2)
        self.assertLess(q, 1)
        self.assertEqual((both, extra), (1, 1))

    def test_remove_exact_times(self):
        sizes, trace, budget = size.inputs()
        q, slopes = size.calibrate(sizes, trace, budget)
        self.assertAlmostEqual(q, 2.013982927386093)
        self.assertAlmostEqual(sum(slopes.values()), 34.82338580909317)
        changed = deepcopy(trace)
        changed["top"][0]["step_ms"][2] += 0.1
        with self.assertRaises(ValueError):
            size.calibrate(sizes, changed, budget)

    def test_complete_report(self):
        text = size.report()
        self.assertIn("| 10007 | 63.5% | 97.8% | 94.1% |", text)
        self.assertIn("63.2 | 66.8 | 130.0 | 133.4", text)
        self.assertIn("22.1%", text)
