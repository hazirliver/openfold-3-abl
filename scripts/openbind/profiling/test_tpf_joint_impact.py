import json
import unittest

from scripts.openbind.profiling import tpf_joint_impact as impact


class Projection(unittest.TestCase):
    def setUp(self):
        self.summary = json.loads((impact.ROOT / impact.SUMMARY).read_text())
        self.trace = json.loads(
            (impact.ROOT / "stack-compile-768-kernels.json").read_text()
        )

    def test_counts(self):
        counts = impact.exposure(self.summary, self.trace)
        self.assertEqual((counts["forwards"], counts["backwards"]), (63856, 18720))
        self.assertEqual(counts["extra_recycles"], 254)
        self.assertAlmostEqual(counts["trace_leaf_ms_per_backward"], 6.666, places=3)

    def test_wrong_wave(self):
        top = self.trace["phases"]["backward"]["top"]
        row = next(r for r in top if r["symbol"] == impact.LEAF)
        row["geometry"][0]["grid"][2] += 1
        with self.assertRaises(ValueError):
            impact.exposure(self.summary, self.trace)

    def test_weight_paired_rounds_before_median(self):
        counts = impact.exposure(self.summary, self.trace)
        samples = dict(a=[[3, 8, 11]] * 3, b=[[2, 8, 10], [3, 6, 9], [4, 9, 13]])
        row = impact.project(samples, counts, "a", "b")
        self.assertEqual(row["wins"], 2)
        self.assertEqual(row["median_ms_saved"], 208)
