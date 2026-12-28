"""Validate the offline build overlap estimates and bounds on elapsed time."""

import itertools
import unittest

from scripts.openbind.profiling import tpf_build_overlap as model


class Projection(unittest.TestCase):
    def test_different_slowest_ranks(self):
        for times in itertools.product((1, 3, 7), repeat=6):
            warm = times[:2]
            prefix, suffix = times[2:4], times[4:]
            started = [a + b for a, b in zip(warm, prefix, strict=True)]
            elapsed = max(a + b for a, b in zip(started, suffix, strict=True))
            lo, hi = model.bounds(max(warm), elapsed, prefix, suffix)
            self.assertLessEqual(lo, max(started))
            self.assertGreaterEqual(hi, max(started))

    def test_build_and_tail(self):
        # Prefix 20 + 10 s. The slowest rank changes for the modified tail.
        control = [[10, 70], [10, 60]]
        trial = [[1, 40], [1, 50]]
        run = model.Schedule(120, 25, 20, 100, control, trial)
        base = model.project(run, 221)
        self.assertEqual(base["first"], 222)
        self.assertAlmostEqual(base["saving"], 20, places=3)
        self.assertAlmostEqual(base["gain"], 20, places=3)
        self.assertAlmostEqual(base["budget"], 20 - 120 / 101, places=3)
        # Only the part of the build after 30 seconds increases elapsed time.
        late = model.project(run, 221, build_factor=2, handoff=1)
        self.assertAlmostEqual(late["wait"], 20, places=3)
        self.assertEqual(late["saving"], -1)
        self.assertEqual(
            model.project(run, 221, build_factor=2, slowdown=0.1)["saving"], 0
        )
        self.assertAlmostEqual(
            model.project(run, 221, slowdown=0.1)["saving"], 17, places=3
        )

    def test_bad_prefix(self):
        for p in ((10, 11, [4], [1]), (10, 20, [-1], [1]), (10, 20, [2], [])):
            with self.assertRaises(ValueError):
                model.bounds(*p)
        run = model.Schedule(100, 5, 10, 50, [[1, 39]], [[1, 40]])
        for kw in (
            dict(slowdown=-0.1),
            dict(build_factor=0),
            dict(handoff=float("nan")),
        ):
            with self.assertRaises(ValueError):
                model.project(run, 221, **kw)

    def test_published(self):
        report = model.report()
        self.assertIn("42 | 266 | 720.34–720.36 | +202.49 | +30.26", report)
        self.assertIn("43 | 266 | 748.16–748.18 | +227.11 | +35.85", report)
        self.assertIn("| 1.25× | 2% | 5 | +0.47% | +0.68% |", report)
