"""Check grouping and step accounting for verified H100 suites."""

import unittest

from scripts.openbind.profiling import hopper_activity as activity


class ActivityTest(unittest.TestCase):
    def test_quarters_preserve_work(self):
        draws = [0] * 4 + [1] * 5 + [2] * 6 + [3] * 7
        times = list(range(1, len(draws) + 1))
        bins = activity.quarters(draws, times)
        for name, scale in (("fast", 0.25), ("all", 1.0), ("slow", 0.25)):
            weights = bins[name]
            for i in range(4):
                self.assertEqual(
                    sum(w for d, w in zip(draws, weights, strict=True) if i == d),
                    draws.count(i) * scale,
                )
        self.assertEqual(bins["fast"][4:9], [1, 0.25, 0, 0, 0])
        self.assertEqual(bins["slow"][4:9], [0, 0, 0, 0.25, 1])
        tied = activity.quarters(draws, [2] * len(draws))
        self.assertEqual(tied["fast"], [0.25] * len(draws))
        self.assertEqual(tied["fast"], tied["slow"])

    def test_rank_progress_and_power(self):
        def gauge(duration, watts):
            return dict(seconds=duration, watts=watts, gpu=100.0, memory=25.0)

        a = [gauge(3, 400), gauge(1, 200)] * 90
        b = [gauge(1, 200), gauge(3, 400)] * 90
        rows = activity.intervals([a, b])
        # Summing individual step maxima would incorrectly cost 6 s per pair.
        self.assertEqual([row["duration"] for row in rows[:2]], [3, 1])
        self.assertEqual(
            activity.stats(rows, [1.0] * 180),
            dict(seconds=2, share=1, watts=350, gpu=100, memory=25),
        )
        self.assertEqual(activity.stats(rows, [1, 0] * 90)["share"], 0.75)

    def test_invalid(self):
        for times in ([1, 2, 3], [1, 1, 2, 0], [1, 1, 2, float("nan")]):
            with self.assertRaises(ValueError):
                activity.quarters([0, 1, 2, 3], times)
        with self.assertRaises(ValueError):
            activity.quarters([0, 1, 2, 4], [1] * 4)
        with self.assertRaises(ValueError):
            activity.intervals([[], []])
