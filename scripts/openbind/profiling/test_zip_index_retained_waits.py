"""Check receiver clocks against both verified timing summaries."""

import unittest
from copy import deepcopy

from scripts.openbind.profiling import zip_index_retained_waits as waits


class RetainedWaits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = waits.card.read(
            waits.card.ROOT / f"{waits.SPEC.timing}-waits.json"
        )

    def test_report(self):
        text = waits.report(self.record)
        for phrase in (
            "173 updates",
            "saved 14.92 s",
            "lost 11.42 s",
            "| 385 | 3 | +1.783",
            "186 of 188",
            "0.73 s",
            "16 | 50% | 0.21 | 6.75 | 11.79",
        ):
            self.assertIn(phrase, text)
        compile(waits.emit(), "receiver", "exec")

    def test_reject_corrupted_export(self):
        for i, j in ((0, 0), (19, 1), (20, 0), (184, 2)):
            record = deepcopy(self.record)
            record["arms"][1][3][i][j] += 1
            with self.subTest(i=i, j=j), self.assertRaises(ValueError):
                waits.check(record)
        with self.assertRaises(ValueError):
            waits.check(self.record | dict(arms=self.record["arms"][::-1]))

    def test_refill_bounds(self):
        # For a constant one-second cadence, ten whole intervening updates
        # separate the end of the refill step and start of the preceding step.
        rows = [[1.0, 0, -9_000_000_000] for _ in range(14)]
        self.assertEqual(waits.refill_slack(rows), [-1, -1])
        rows[12][2] -= 2_000_000_000
        self.assertEqual(waits.refill_slack(rows), [-1, 1])

    def test_replay(self):
        control, arm = self.record["arms"]
        # A request exactly at the preceding boundary violates ready order
        # in this control. Do not silently clamp its inferred service to zero.
        with self.assertRaisesRegex(ValueError, r"Rank 7 step 219 implied -0\.111"):
            waits.replay(control, 12)
        for exposure in (0.5, 1):
            self.assertAlmostEqual(waits.replay(arm, 12, 0, exposure), 0)
        with self.assertRaises(ValueError):
            waits.replay(arm, 11)
        self.assertLess(abs(waits.replay(arm, 16)), 0.01)
        self.assertGreater(waits.replay(arm, 16, 0.02), 13)
