"""Recheck replay pricing against saved data without connecting to a scheduler."""

import ast
import json
import unittest

from scripts.openbind.profiling import stack_shape_budget as s


class BudgetTest(unittest.TestCase):
    def test_saved_summary(self):
        ast.parse(s.emit())
        path = s.FILES / (s.STACK + "shape-budget.json")
        ref = json.loads(path.read_bytes())
        checked = s.schedule8()
        control = json.loads((s.FILES / (s.STACK + "2x8-clean.json")).read_bytes())
        sample = s.moments([[1] * 200] * 16, 16)
        two = dict(receipt=control, moments={k: ref["jobs"]["9368"][k] for k in sample})
        self.assertEqual(s.budget(checked, two), ref)
        checked["sample"].reverse()
        with self.assertRaises(ValueError):
            s.budget(checked, two)

    def test_remove_warmup_and_align(self):
        rows = [[10000] * 20 + [1] * 180 for _ in range(8)]
        for i in range(180):
            rows[i % 8][20 + i] = 10
        m = s.moments(rows, 8)
        self.assertEqual(m["sum_max_sq"], 180 * 100)
        self.assertEqual(m["sum_sq"], 180 * 107)
        self.assertEqual(m["peak_max"], 10)
        self.assertEqual(m["p95_max"], 10)
        e = s.estimate(m, [1_000_000] * 5, 8, 10.0)
        self.assertEqual(e["half_max_ms"], 50)
        self.assertEqual(e["half_max_pct_time"], 0.5)
        for args in [
            (rows, 16),
            (rows[:-1], 8),
            ([[True] * 200] * 8, 8),
            ([[1] * 199] * 8, 8),
        ]:
            with self.assertRaises(ValueError):
                s.moments(*args)
        for field in ("sum_max_sq", "sum_sq", "timed_updates", "ranks", "peak_max"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                s.estimate(m | {field: 0}, [1], 8, 10)
