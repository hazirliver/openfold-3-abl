"""CPU checks for the eight-rank backward and gradient sync timing estimates."""

import unittest

from scripts.openbind.profiling import index_sync_budget as budget

MS = 10**6


class CheckedClocks(unittest.TestCase):
    def test_data(self):
        report = budget.report()
        self.assertIn("**660 ms**", report)
        self.assertIn("**158 ms**", report)
        self.assertIn("| 9723 | 51.0 | 102.0 | 255.1 |", report)
        self.assertIn("46/8,899", report)

    def test_changed_totals_without_pins(self):
        from unittest.mock import patch

        path = budget.card.ROOT / f"{budget.STEM}-9723.json"
        with patch.dict(budget.PINS, {9723: ""}):
            data = budget.card.read(path)
            budget.check(data, 9723, candidate=True)
            for key in ("samples", "seconds", "direct_w", "joules", "activity_pct"):
                data = budget.card.read(path)
                data["groups"]["late"][key] += 1
                with self.subTest(field=key), self.assertRaises(ValueError):
                    budget.check(data, 9723, candidate=True)
            for key in ("sync_ns", "backward_ns"):
                data = budget.card.read(path)
                data["steps"][0][key][0] += MS
                with self.subTest(field=key), self.assertRaises(ValueError):
                    budget.check(data, 9723, candidate=True)


class Backward(unittest.TestCase):
    def test_latest_rank_changes(self):
        # Rank 0 arrives last. Rank 7 starts 2 ms ahead and saves only 2 ms
        # at full reduction, so it sets the limit after a 20% reduction.
        offsets = [0, *([-18 * MS] * 6), -2 * MS]
        backward = [12 * MS, *([3 * MS] * 6), 2 * MS]
        for fraction, expected in ((0, 0), (0.125, 1.5), (0.2, 2.4), (0.5, 3), (1, 4)):
            with self.subTest(fraction=fraction):
                self.assertAlmostEqual(
                    budget.advance(offsets, backward, fraction), expected
                )
                self.assertAlmostEqual(
                    budget.advance(offsets[::-1], backward[::-1], fraction), expected
                )

    def test_tied_arrivals(self):
        # Of two equally late ranks, the one with less backward work limits
        # the gain. The result is in milliseconds even for a sub-ms gap.
        offsets = [0, 0] + [-MS] * 6
        backward = [MS, 123456] + [1] * 6
        self.assertAlmostEqual(budget.advance(offsets, backward, 0.5), 0.061728)

    def test_invalid_inputs(self):
        offsets, backward = [0] * 8, [MS] * 8
        for a, b in (
            (None, backward),
            (offsets, None),
            (tuple(offsets), backward),
            (offsets, tuple(backward)),
            (offsets[:-1], backward),
            (offsets, backward + [1]),
            (offsets[:-1], backward[:-1]),
            ([-1] * 8, backward),
            ([1] + offsets[1:], backward),
            (offsets[:-1] + [-1.0], backward),
            (offsets[:-1] + [False], backward),
            *((offsets, backward[:-1] + [x]) for x in (0, -1, True, 1.0, "2")),
        ):
            with self.subTest(offsets=a, backward=b), self.assertRaises(ValueError):
                budget.advance(a, b, 0.5)
        for value in (-0.01, 1.01, float("nan"), float("inf"), True, None, "0.5"):
            with self.subTest(fraction=value), self.assertRaises(ValueError):
                budget.advance(offsets, backward, value)


class Sync(unittest.TestCase):
    def test_partition(self):
        for start in (0, 10**16 + 1):
            for gap, expected in ((0, (0, 9)), (3, (3, 6)), (9, (9, 0)), (20, (9, 0))):
                with self.subTest(start=start, gap=gap):
                    parts = budget.split_sync(start, start + 9, start + gap)
                    self.assertEqual(parts, expected)
                    self.assertTrue(all(type(part) is int for part in parts))

    def test_invalid_times(self):
        for args in (
            (-1, 1, 0),
            (1, 1, 1),
            (2, 1, 3),
            (2, 4, 1),
            (False, 3, 1),
            (0, True, 1),
            (0, 3, False),
            (0.0, 2, 1),
            (0, 2.0, 1),
            (0, 2, 1.0),
            (0, 2, None),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                budget.split_sync(*args)

    def test_emit_only_for_checked_traces(self):
        for job in (9718, 9723):
            program = budget.emit(job)
            self.assertIsInstance(program, str)
            compile(program, "index-sync-budget", "exec")
        for job in (9717, 9721, 9724, 9718.0, True, "9723", None):
            with self.subTest(job=job), self.assertRaises(ValueError):
                budget.emit(job)
