"""Fail closed when a panel or its seed mean cannot be reconciled."""

import unittest

from scripts.openbind.profiling import panel_tail as tail


class PanelTailTest(unittest.TestCase):
    def test_different_metric_eligibility(self):
        left = {i: dict(a=1.0) for i in range(4)}
        left[1]["b"] = 1.0
        right = {i: dict(v) for i, v in left.items()}
        right[1]["b"] = 0.5
        right[2]["a"] = 1.5
        quality = dict(
            weights=dict(a=2, b=3),
            metrics=dict(a=dict(targets=list(left)), b=dict(targets=[1])),
        )
        parts = tail.contribution(quality, left, right, -0.25)
        self.assertAlmostEqual(parts[1], -0.30)
        self.assertAlmostEqual(parts[2], 0.05)
        with self.assertRaises(ValueError):
            tail.contribution(quality, left, right, 0.0)
        right[3]["b"] = 1.0
        with self.assertRaises(ValueError):
            tail.contribution(quality, left, right, -0.25)

    def test_keep_all_five(self):
        changes = [0.01] * 4 + [-0.08]
        pair = dict(
            selection=dict(delta=-0.008),
            rmsd=dict(delta=0.2),
            per_seed=[dict(seed=i, delta=v) for i, v in enumerate(changes)],
        )
        seeds = [
            ({0: v, 1: 0, 2: 0, 3: 0}, float(i == 4), {0: 4.0})
            for i, v in enumerate(changes)
        ]
        q = tail.worst_seed(pair, seeds)
        self.assertEqual(q["seed"], 4)
        self.assertEqual(q["largest_negative"], -0.08)
        self.assertEqual(q["mean_other_seeds"], 0.01)
        with self.assertRaises(ValueError):
            tail.worst_seed(dict(pair, selection=dict(delta=0.01)), seeds)
        with self.assertRaises(ValueError):
            tail.worst_seed(pair, seeds[:-1])
