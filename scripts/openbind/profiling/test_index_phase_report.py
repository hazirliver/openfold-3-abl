"""Exposure, sensor alignment and the registered independent clocks."""

import unittest

from scripts.openbind.profiling import index_phase_report as report


class PhaseReport(unittest.TestCase):
    def test_last_changes(self):
        offsets = [0, -(10**6)] + [-(10**9)] * 6
        times = [100_000_000, 10_000_000] + [0] * 6
        self.assertEqual(report.advance(offsets, times, 0.1), 2.0)
        self.assertEqual(report.advance(offsets, times, 0), 0.0)
        self.assertEqual(report.advance(offsets, [0] * 8, 1), 0.0)
        for fraction in (-0.01, True, 1.1):
            with self.assertRaises(ValueError):
                report.advance(offsets, times, fraction)

    def test_required(self):
        self.assertAlmostEqual(report.required(lambda r: min(10 * r, 3 + r), 3.5), 0.5)
        self.assertIsNone(report.required(lambda r: r, 2))

    def test_alignment(self):
        row = {
            "phases": {"x": {"seconds": 3, "alignment_seconds": 2, "activity_pct": 90}},
            "active_s": {"x": [1.7, 1.8, 1.9]},
        }
        lo, hi = report.sensitivity(row, "x")
        self.assertAlmostEqual(lo, 100 / 192)
        self.assertAlmostEqual(hi, 300 / 192)
        self.assertAlmostEqual(report.inactive(row["phases"]["x"]), 300 / 192)

    def test_evidence(self):
        text = report.report()
        for expected in (
            "198.6 | 163.4–231.0",
            "96.64 ms | 96.84 ms | 1.92%",
            "97.35 ms | 96.35 ms | 4.76%",
            "79.79 ms | 79.75 ms | 11.62%",
            "41,062 kernels",
            "81 sync API",
            "121.3 ms",
            "92.73 ms",
        ):
            self.assertIn(expected, text)


if __name__ == "__main__":
    unittest.main()
