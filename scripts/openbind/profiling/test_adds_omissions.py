"""Check selection weights, missing evidence and full checkpoint reproduction."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.openbind.profiling import adds_omissions as om


class Omissions(unittest.TestCase):
    def setUp(self):
        self.weights = dict(shared=1.0, only=3.0, missing=9.0)

        def sample(i, change):
            rows = {
                str(j): dict(shared=float(i + j * change), rmsd=float(10 + i - change))
                for j in range(4)
            }
            rows["0"]["only"] = float(i - change)
            return rows

        self.arms = {
            arm: [sample(i, delta) for i in range(5)]
            for arm, delta in (("original", 0), ("fused", 1))
        }

        def values(x, delta):
            return dict(original=x, fused=x + delta, delta=delta)

        self.published = dict(
            selection=values(2.0, -0.375),
            rmsd=values(12.0, -1.0),
            per_seed=[dict(seed=i, **values(i, -0.375)) for i in range(5)],
        )

    def run_stats(self):
        return om.summarize(self.arms, self.weights, self.published)

    def test_different_support_and_partial_coverage(self):
        result = self.run_stats()
        self.assertEqual(result["metrics"], 2)
        self.assertEqual(result["remaining"], [1, 2, 2, 2])
        self.assertEqual(result["rmsd"], [-1.0] * 4)
        self.assertEqual(result["restricted"], [-0.375] * 3 + [1.5])
        self.assertEqual(result["selection"][-1], 2.0)
        self.assertEqual(result["case_effect"][-1], 0.5)
        self.assertAlmostEqual(result["selection"][0], -0.5)
        self.assertAlmostEqual(result["case_effect"][0], -0.125)

    def test_arm_specific_support(self):
        del self.arms["original"][4]["0"]["only"]
        with self.assertRaises(ValueError):
            self.run_stats()

    def test_changed_seed_despite_same_mean(self):
        self.published["per_seed"][0]["original"] += 0.01
        self.published["per_seed"][1]["original"] -= 0.01
        with self.assertRaises(ValueError):
            self.run_stats()

    def test_unavailable_omitted_score(self):
        self.weights["shared"] = 0.0
        with self.assertRaises(ValueError):
            om.score(self.arms["fused"], self.weights, ["1", "2", "3"])

    def test_nonfinite_value(self):
        self.arms["original"][4]["0"]["only"] = float("inf")
        with self.assertRaises(ValueError):
            self.run_stats()

    def test_archive_and_pin(self):
        root = (
            Path(__file__).resolve().parents[3]
            / "docs/research/profiling/hopper-20261225"
        )
        self.assertEqual(
            om.report(root) + "\n", (root / "adds-omissions.md").read_text()
        )
        data = json.loads((root / "adds-omissions.json").read_text())
        data[0]["selection"][1] += 1e-9
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "adds-omissions.json").write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                om.report(Path(tmp))
