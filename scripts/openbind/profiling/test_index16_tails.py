"""Test slow-rank changes, clock boundaries and the two pinned timing pairs."""

import unittest

from scripts.openbind.profiling import index16_tails as tails


class Tails(unittest.TestCase):
    def test_nearest_rank(self):
        self.assertEqual(tails._p95(range(1, 181)), 171)
        self.assertEqual(tails._p95(range(179, 0, -1)), 171)

    def test_rank_crosses_boundary(self):
        times = [[12, 8, 10], [10, 10, 10], [10, 10, 12]]
        self.assertEqual(tails._windows(times, 1), [12, 10, 12])
        self.assertEqual(tails._windows(times, 2), [10, 11])
        self.assertEqual(tails._events(times, 0.5), [(221, 0, 2, -2)])
        self.assertEqual(tails._events(times, 2), [])
        with self.assertRaises(ValueError):
            tails._windows(times, 4)
        with self.assertRaises(ValueError):
            tails._windows([*times, [1, 1]], 2)

    def test_recomputed(self):
        page = tails.report()
        for expected in (
            "12.077 | 12.024 | 11.685 | 10.496",
            "11.603 | 11.581 | 11.299 | 10.186",
            "11.956 | 11.859 | 11.675 | 10.817",
            "12.118 | 11.858 | 11.611 | 10.599",
            "4 | 4 | 4 | 2 | 4/4 | 15.3",
            "8 | 8 | 7 | 4 | 8/8 | 21.6",
        ):
            self.assertIn(expected, page)

    def test_wrong_summary(self):
        power = tails.index16_seed_power
        data = tails.card.read(tails.card.ROOT / (power.STEM + "-power.json"))
        timing = tails.card.read(tails.card.ROOT / (power.STEM + "-pair.json"))
        wrong = timing["indexed"] | {"p95_max_rank_seconds": 10.0}
        with self.assertRaises(ValueError):
            tails._summary(power, "indexed", data, wrong)
