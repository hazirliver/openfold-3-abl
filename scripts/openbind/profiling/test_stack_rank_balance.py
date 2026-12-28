"""Check the eight-rank height screen with synthetic and archived clocks."""

import math
import unittest
from statistics import fmean
from unittest.mock import patch

from scripts.openbind.profiling import stack_rank_balance as balance

PAIRS = [(0, 3), (1, 4), (2, 5)]
ENTRIES = [400, 300, 300, 50, 50, 50, 100, 100]


class Projection(unittest.TestCase):
    def test_tallest_donates_to_shortest(self):
        heights = [1, 8, 4, 3, 7, 5, 6, 2]
        pairs = balance._pairs(heights)
        self.assertEqual(pairs, [(1, 0), (4, 7), (6, 3)])
        entries = [100 * h for h in heights]
        self.assertEqual(balance.project(entries, pairs, 50, 5), 45)
        reverse = [(b, a) for a, b in pairs]
        self.assertEqual(balance.project(entries, reverse, 50, 5), -55)

    def test_conservation(self):
        # Isolate each rank's change by making it decisively last in turn.
        for fee in (0, 3.5):
            savings = []
            for i in range(8):
                entries = ENTRIES.copy()
                entries[i] += 1000
                before = entries.copy()
                savings.append(balance.project(entries, PAIRS, 40, fee))
                self.assertEqual(entries, before)
            self.assertEqual(savings, [40 - fee] * 3 + [-40 - fee] * 3 + [0, 0])
            self.assertEqual(math.fsum(savings), -6 * fee)

    def test_reselect_last(self):
        # All three donors can give 100 ms. Each participating rank pays 10.
        self.assertEqual(balance.project(ENTRIES, PAIRS, 100, 10), 90)
        for rank, before, expected in (
            (5, 260, 30),  # a different pair's helper ends at 370
            (3, 350, -60),  # the original last donor's helper ends at 460
            (4, 410, -110),  # the helper was already last
            (7, 390, 10),  # an untouched rank limits the saving
            (6, 420, 0),  # an untouched rank remains last
        ):
            entries = ENTRIES.copy()
            entries[rank] = before
            with self.subTest(rank=rank):
                self.assertEqual(balance.project(entries, PAIRS, 100, 10), expected)

    def test_bad_shapes_and_ranks(self):
        for heights in ([1] * 7, [1] * 9, *([1] * 7 + [v] for v in (0, -1, True, 5.0))):
            with self.subTest(heights=heights), self.assertRaises(ValueError):
                balance._pairs(heights)
        for pairs in (
            PAIRS[:-1],
            PAIRS + [(6, 7)],
            [(0,), *PAIRS[1:]],
            [(0, 3, 6), *PAIRS[1:]],
            [(0, 0), *PAIRS[1:]],
            [(0, 4), *PAIRS[1:]],
            [(3, 1), *PAIRS[1:]],
            [(False, 3), *PAIRS[1:]],
            *([(0, v), *PAIRS[1:]] for v in (-1, 8, 3.0)),
        ):
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                balance.project(ENTRIES, pairs, 100, 0)

    def test_bad_times(self):
        for entries in (ENTRIES[:-1], ENTRIES + [0], [400, 300, 99, *ENTRIES[3:]]):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                balance.project(entries, PAIRS, 100, 0)
        for value in (-1, math.inf, math.nan, True, "1"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    balance.project([*ENTRIES[:-1], value], PAIRS, 100, 0)
                with self.assertRaises(ValueError):
                    balance.project(ENTRIES, PAIRS, value, 0)
                with self.assertRaises(ValueError):
                    balance.project(ENTRIES, PAIRS, 100, value)


class Deadlines(unittest.TestCase):
    def test_wait_for_return(self):
        # Earliest result on rank 0 is 50 + 100 + 10 = 160 ms. With
        # 200 ms left on the donor that caps the saving at 40 ms.
        for tail, expected in ((0, 90), (200, 40), (240, 0), (350, 0)):
            suffix = [tail] + [0] * 7
            self.assertEqual(
                balance.idle_only(ENTRIES, PAIRS, suffix, 100, 10), expected
            )

    def test_invalid_tail(self):
        for suffix in ([0] * 7, *([t] + [0] * 7 for t in (-1, 401, math.nan, True))):
            with self.assertRaises(ValueError):
                balance.idle_only(ENTRIES, PAIRS, suffix, 100, 10)

    def test_delivery_deadline(self):
        report = balance.report()
        self.assertIn("| 50 ms | 169 ms |", report)
        self.assertIn(
            "| 9349 | 133.1 | 129.0 | 56.4 | 24.0 | 0.0 | 3544.0 ms |",
            report,
        )

    def test_deadline_includes_clipping(self):
        cases = [([1000] * 3 + [400] * 5, PAIRS, [120] * 3 + [0] * 5)]
        # Peer starts at 400, runs for 200 + 50, then the donor needs
        # 120 ms to clip. It must finish by 900 to save at least 100.
        self.assertEqual(balance.cutoff(cases, 50), 130)
        self.assertIsNone(balance.cutoff(cases, 101))


class Thresholds(unittest.TestCase):
    def test_piecewise_mean(self):
        # One step saves 100 - cost. The other is capped at 10 ms until
        # the donor overtakes the untouched rank at cost 90.
        cases = [(ENTRIES, PAIRS), ([*ENTRIES[:-1], 390], PAIRS)]
        for target, budget in ((0, 100), (10, 90), (40, 30), (55, 0)):
            with self.subTest(target=target):
                self.assertAlmostEqual(
                    balance.overhead_budget(cases, 100, target), budget
                )
        self.assertIsNone(balance.overhead_budget(cases, 100, 56))
        self.assertIsNone(balance.overhead_budget([([100] * 8, PAIRS)], 20, 0))

    def test_untouched_rank_can_mask_costs_larger_than_the_work(self):
        entries = [10, 9, 8, 0, 0, 0, 1000, 500]
        cases = [(entries, PAIRS)]
        self.assertAlmostEqual(balance.overhead_budget(cases, 1, 0), 991)
        self.assertEqual(balance.project(entries, PAIRS, 1, 991), 0)
        self.assertEqual(balance.project(entries, PAIRS, 1, 992), -1)
        self.assertIsNone(balance.overhead_budget(cases, 1, 1))

    def test_bad_thresholds(self):
        with self.assertRaises(ValueError):
            balance.overhead_budget([], 1, 0)
        for target in (-1, True, False, math.nan, math.inf, 101):
            with self.subTest(target=target), self.assertRaises(ValueError):
                balance.overhead_budget([(ENTRIES, PAIRS)], 100, target)


class ArchivedClocks(unittest.TestCase):
    def test_delivery_window(self):
        clocks, heights = balance.evidence()
        self.assertEqual(set(clocks), {9333, 9349, 9672, 9677})
        self.assertEqual(len(heights), 24)
        self.assertEqual(heights[0], [1716, 6946, 4554, 6888, 2696, 5647, 4087, 2205])
        self.assertEqual(heights[-1], [3909, 5682, 14388, 2973, 5622, 9646, 3989, 5366])
        self.assertAlmostEqual(clocks[9349][0][0], 7416.204952)
        cases = list(zip(clocks[9349], map(balance._pairs, heights), strict=True))
        net = [balance.project(e, p, 200, 50) for e, p in cases]
        self.assertEqual(sum(t > 0 for t in net), 23)
        self.assertAlmostEqual(fmean(net), 132.14631267)
        self.assertAlmostEqual(balance.overhead_budget(cases, 200, 0), 195.63567569)
        self.assertAlmostEqual(balance.overhead_budget(cases, 200, 100), 86.73864305)
        self.assertIsNone(balance.overhead_budget(cases, 100, 100))

    def test_changed_clock_pin(self):
        with patch.dict(balance.PINS, {9677: "0" * 64}), self.assertRaises(ValueError):
            balance.evidence()
