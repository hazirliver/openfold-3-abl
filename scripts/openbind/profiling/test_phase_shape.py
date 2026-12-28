"""Validate the out-of-sample test without disclosing rank records."""

import ast
import unittest
from copy import deepcopy

from scripts.openbind.profiling import phase_shape as shape


def windows(per, *, shift=0):
    out = []
    for step in shape.STEPS:
        for node in range(8 // per):
            rows = []
            for rank in range(node * per, (node + 1) * per):
                # Independent, arbitrary offsets on each host and update.
                offset = (1 + node + step + shift) * 1_000_000
                height = 1000 + 100 * rank + 5 * step
                back = 10_000 * height
                wait = 1_000 * height
                costs = [back] + [0] * (len(shape.COLUMNS) - 2) + [wait, offset]
                rows.append([height, sum(costs), *costs])
            out.append([step, node, rows])
    return out


class TestPredictor(unittest.TestCase):
    def setUp(self):
        self.cases = {
            9333: windows(8),
            9334: windows(4, shift=530),
            9349: windows(8, shift=7),
        }

    def test_held_out_layouts(self):
        report = shape.analyze(self.cases)
        self.assertEqual(report["test_windows"], {"9333": 12, "9334": 24, "9349": 12})
        model = report["models"]["1"]
        for field, expected in [
            ("arrival", 11),
            ("backward", 10),
            ("excluding_wait", 10),
            ("wait", 1),
        ]:
            self.assertAlmostEqual(model[field]["slope"], expected)
            for result in model[field]["test"].values():
                self.assertAlmostEqual(result["relative_mse_reduction"], 1)
                self.assertAlmostEqual(result["median_max_error_ms"], 0)
        self.assertIsNone(model["remainder"]["test"]["9334"]["relative_mse_reduction"])
        self.assertAlmostEqual(model["arrival"]["test"]["9334"]["actual_max_ms"], 1.65)

    def test_fit_cannot_see_late_updates(self):
        cases = deepcopy(self.cases)
        for rows in cases.values():
            for step, _, group in rows:
                if step > 232:
                    for row in group:
                        row[1] += 100_000_000 - 2 * row[2]
                        row[2] = 100_000_000 - row[2]
        results = shape.analyze(cases)["models"]["1"]["backward"]
        self.assertAlmostEqual(results["slope"], 10)
        self.assertAlmostEqual(results["test"]["9349"]["relative_mse_reduction"], -3)

    def test_changed_height(self):
        self.cases[9334][-1][-1][-1][0] += 1
        with self.assertRaises(ValueError):
            shape.analyze(self.cases)

    def test_emission(self):
        source = shape.emit()
        ast.parse(source)
        self.assertIn("proof = extract(root, job)", source)
        self.assertIn("view = skew(root, proof, segments)", source)
        self.assertNotIn("if __name__", source)


if __name__ == "__main__":
    unittest.main()
