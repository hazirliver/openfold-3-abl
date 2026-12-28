"""Check arrival reselection, ties and calibration-domain filtering."""

import unittest

from scripts.openbind.profiling import height_tail as model


class HeightCosts(unittest.TestCase):
    def test_reselect_after_speedup(self):
        arrivals = [0, -5] + [-100] * 6
        terms = [40, 2] + [5] * 6
        self.assertEqual(model.speedup(arrivals, terms, 0), (0, False))
        self.assertEqual(model.speedup(arrivals, terms, 0.5), (6, True))
        self.assertEqual(model.speedup(arrivals, terms, 1), (7, True))
        with self.assertRaises(ValueError):
            model.speedup(arrivals[1:], terms, 1)

    def test_exclude_whole_update(self):
        heights = [[1000] * 200 for _ in range(8)]
        arm = dict(
            job=1,
            timelines=[
                dict(
                    rows=[dict(step=i, arrival_relative_ms=-r) for i in range(201, 401)]
                )
                for r in range(8)
            ],
        )
        heights[1][-1] = 2001
        heights[0][31] = 99  # Already excluded capture.
        observed = model.screen(arm, heights, [500, 2000], 1.25)
        self.assertEqual(observed["excluded"], 1)
        self.assertEqual(observed["eligible"], 163)
        self.assertEqual(observed["by_percent"]["50"]["mean_ms"], 0.625)
