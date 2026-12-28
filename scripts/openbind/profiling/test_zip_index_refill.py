"""Verify the relative-clock reader, boundary cases and queue model."""

import itertools
import unittest
from copy import deepcopy

from scripts.openbind.profiling import zip_index_refill as model


class Refill(unittest.TestCase):
    def test_emit(self):
        code = model.emit()
        compile(code, "reader", "exec")
        self.assertIn("report.check_source()", code)
        self.assertIn("7f51dea4", code)
        self.assertIn(model.WINDOW, code)

    def test_clock_bounds(self):
        rows = [[[100, 20, -2] for _ in range(8)] for _ in range(180)]
        clocks = [[[i * 1000, 10, 4] for _ in range(8)] for i in range(180)]
        raw = dict(job=9595, first=221, last=400, depth=12, rows=clocks)
        intervals = model.gaps(raw, rows)
        self.assertEqual(intervals[11], [])
        self.assertEqual(intervals[12][0], (10984, 11002))
        self.assertEqual(model.replay(rows, intervals, 0), [0] * 180)
        for ijk, value in (((10, 0, 0), 0), ((172, 0, 1), False), ((1, 3, 2), -1)):
            bad = deepcopy(raw)
            i, j, k = ijk
            bad["rows"][i][j][k] = value
            with self.assertRaises(ValueError):
                model.gaps(bad, rows)
        for overwrite in (dict(depth=8), dict(job=9594), dict(rows=clocks[1:])):
            with self.assertRaises(ValueError):
                model.gaps(raw | overwrite, rows)
        rows[90][1][-1] = 11
        with self.assertRaises(ValueError):
            model.gaps(raw, rows)

    def test_interval_extrema(self):
        for a, b in itertools.product((-12, 0, 42), repeat=2):
            for lo, hi in ((-50, -4), (-8, 25), (12, 64)):
                samples = [model.advance(g, a, b) for g in range(lo, hi + 1)]
                self.assertEqual(min(samples), min(samples[0], samples[-1]))
                self.assertEqual(max(samples), max(samples[0], samples[-1]))
                self.assertGreaterEqual(min(samples), min(a, b))
                self.assertLessEqual(max(samples), max(a, b))

    def test_critical_rank_changes(self):
        rows = [[[100, 30, -100], [90, 4, -100]], [[100, 15, 7], [95, 10, -100]]]
        # First step, second rank becomes last at 86. Next step the
        # first rank waits for delivery and loses its entire 14 ns lead.
        self.assertEqual(model.replay(rows, [[], []], 100), [14 / 1e9, 15 / 1e9])

    def test_fixed_initial_deliveries_and_refill(self):
        rows = [[[100, 1, -100]] for _ in range(14)]
        rows[-1][0][2] = 1
        gaps = [[] for _ in range(12)] + [[(-20, -20)], [(-20, 20)]]
        # The first take cannot advance. Only the second advances by one ns.
        self.assertEqual(model.replay(rows, gaps, 100)[-1], 1 / 1e9)
        self.assertEqual(model.replay(rows, gaps, 100, True)[-1], 2 / 1e9)

    def test_absolute_clock_replay(self):
        # Simulate each rank's serial worker on an absolute ns clock. Refill
        # immediately upon acquisition so the observed gap has zero width.
        def simulate(cut, delay):
            ms = 1_000_000
            rows, clocks, syncs, takes = [], [], [], []
            request = 0
            ready = [-12 * ms] * 8
            for i in range(180):
                batch, spans, take, arrivals = [], [], [], []
                for r in range(8):
                    if i < 12:
                        ready[r] = (i - 12) * ms
                    else:
                        start = max(ready[r], takes[i - 12][r])
                        service = 1800 if r == 3 and i in (17, 58, 131) else 25
                        ready[r] = start + (service + delay) * ms
                    acquired = max(request, ready[r])
                    take.append(acquired)
                    post = (40 - 4 * r) * ms
                    arrival = acquired + (70 + 3 * r) * ms + post * (100 - cut) // 100
                    arrivals.append(arrival)
                    batch.append([arrival - request, post, ready[r] - request])
                    spans.append([request, acquired - request, 0])
                request = max(arrivals)
                syncs.append(request)
                takes.append(take)
                rows.append(batch)
                clocks.append(spans)
            return syncs, rows, clocks

        control, rows, clocks = simulate(0, 0)
        self.assertGreater(rows[17][3][2], 0)
        raw = dict(job=9595, first=221, last=400, depth=12, rows=clocks)
        ranges = model.gaps(raw, rows)
        self.assertLess(ranges[12][3][1], 0)  # Refill limits the worker.
        self.assertGreater(ranges[18][3][0], 0)  # Previous delivery limits it.
        for cut, delay in ((50, 0), (50, 20), (100, 120)):
            trial, _, _ = simulate(cut, delay)
            expected = [(a - b) / 1e9 for a, b in zip(control, trial, strict=True)]
            for high in (False, True):
                with self.subTest(cut=cut, delay=delay, high=high):
                    actual = model.replay(rows, ranges, cut, high, delay)
                    self.assertEqual(actual, expected)

    def test_allocation_thresholds(self):
        folder = model.budget.ROOT / "hopper-20261225"
        load = model.budget.phase.load
        rows = load(folder / "zip-index-384-window.json", model.WINDOW)["rows"]
        raw = load(folder / "zip-index-384-refill.json", model.REFILL)
        ranges = model.gaps(raw, rows)
        target = 1037 * 1000 / (101 * 180)
        for delay, below, passing in ((0, 52.9, 53.0), (20, 60.4, 60.5)):
            with self.subTest(delay=delay):
                self.assertLess(model.rate(rows, ranges, below, delay_ms=delay), target)
                self.assertGreaterEqual(
                    model.rate(rows, ranges, passing, delay_ms=delay), target
                )
        ceiling = model.rate(rows, ranges, 100, delay_ms=50)
        self.assertAlmostEqual(ceiling, 43.0244151)
        self.assertLess(ceiling, target)

    def test_archive(self):
        folder = model.budget.ROOT / "hopper-20261225"
        result = model.analyze(folder)
        self.assertEqual((result["prev"], result["refill"]), (1083, 261))
        self.assertEqual(result["pct"], [53.0, 60.5, None])
        self.assertEqual(result["steady"], 33.2)
        self.assertAlmostEqual(result["table"][2]["low_ms"], 54.356, places=3)
        self.assertIn("10.904 → 10.040 → 8.413", model.report(result))
