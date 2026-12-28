"""Offline tests of board ordering, per-update measurements and demeaning."""

import io
import unittest
from contextlib import redirect_stdout

from scripts.openbind.profiling import stack_power_height as height


class WorkloadPower(unittest.TestCase):
    def test_common_effects(self):
        x = [[(b + 1) * (i + 1) for i in range(10)] for b in range(8)]
        y = [
            [100 + 12 * b - 3 * i + 0.008 * n for i, n in enumerate(row)]
            for b, row in enumerate(x)
        ]
        r, slope = height.fit(x, y)
        self.assertAlmostEqual(r, 1)
        self.assertAlmostEqual(slope, 8)
        for n in height.omit_boards(x, y):
            self.assertAlmostEqual(n, 8)
        with self.assertRaises(ValueError):
            height.fit(x, y[:-1])

    def test_real_windows(self):
        report = height.report()
        self.assertIn("| 9626 | +0.860 | +7.65 |", report)
        self.assertIn("602 of 770", report)
        self.assertIn("| 9390 | +0.857 |", report)
        self.assertEqual(report.count(" to +"), 7)
        out = io.StringIO()
        with redirect_stdout(out):
            height.emit()
        compile(out.getvalue(), "check", "exec")

    def test_receipt_rejects_shift(self):
        data = height.card.read(height.card.ROOT / height.FILE)
        _, rows = height.validated(data)
        raw = dict(heights=data["heights"], previous=rows[:-2], current=rows[-2:])
        actual, _ = height.validated(raw, private=True)
        self.assertEqual(actual, data)
        # Rotate heights with no change in mean. Step ordering must be checked.
        first = data["heights"][0]
        first.append(first.pop(0))
        with self.assertRaises(ValueError):
            height.validated(data)
        first.insert(0, first.pop())
        rows[0]["windows"].reverse()
        with self.assertRaises(ValueError):
            height.validated(raw, private=True)
        rows[-1]["windows"].reverse()
        with self.assertRaises(ValueError):
            height.validated(data)
