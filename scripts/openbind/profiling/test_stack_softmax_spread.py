"""Verify softmax sensitivity by omitting one observation or whole group."""

import unittest
from statistics import fmean
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import stack_repeats
from scripts.openbind.profiling import stack_softmax_spread as spread


class Spread(unittest.TestCase):
    def test_ranges(self):
        matrix = [[float(4 * i + j - 14) for j in range(4)] for i in range(5)]
        row = spread.summarize(matrix)
        one, seeds, targets = spread.omissions(row)
        self.assertEqual(one, fmean(range(-14, 5)))
        for groups, observed in (
            (matrix, seeds),
            (list(zip(*matrix, strict=True)), targets),
        ):
            omitted = [
                fmean(x for i, group in enumerate(groups) if i != n for x in group)
                for n in range(len(groups))
            ]
            self.assertEqual(observed, (min(omitted), max(omitted)))
        self.assertEqual(row["higher"], 5)
        self.assertEqual(row["lower"], 14)
        for bad in (matrix[:-1], [r[:-1] for r in matrix], [[float("nan")] * 4] * 5):
            with self.assertRaises(ValueError):
                spread.summarize(bad)

    def test_published(self):
        report = "\n".join(stack_repeats._concentration(card.ROOT))
        self.assertIn("−0.006199 to +0.041513", report)
        self.assertIn("+0.020172 to +0.036762", report)
        self.assertIn("−0.009738 to +0.000360", report)
        result = card.read(card.ROOT / "stack-seed43-softmax-768-quality.json")
        row = card.read(card.ROOT / "stack-seed43-softmax-768-rmsd.json")
        self.assertEqual(spread.validate(row, result), row)
        for bad in (
            dict(quality_job=9664),
            dict(higher=True),
            dict(lower=11),
            dict(median=float("inf")),
            dict(by_seed=row["by_seed"][:-1]),
            dict(by_target_sorted=row["by_target_sorted"][::-1]),
            dict(mean=0.0),
            dict(unknown=0),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                spread.validate(row | bad, result)
        with self.assertRaises(ValueError):
            spread.validate(row, result | dict(quality_job=9664))

    def test_reordered_seeds(self):
        old = card.read

        def reader(path):
            data = old(path)
            if path.name.endswith("-rmsd.json"):
                data["by_seed"].reverse()
            return data

        with patch.object(card, "read", reader), self.assertRaises(ValueError):
            stack_repeats._concentration(card.ROOT)
