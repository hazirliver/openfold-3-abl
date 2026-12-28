"""Portable arithmetic checks and optional verification of the saved H100 receipts."""

import json
import unittest

from scripts.openbind.profiling import residual_estimate as projection
from scripts.openbind.profiling.test_residual_bf16 import example


class TestEstimate(unittest.TestCase):
    def test_replay_is_included(self):
        result = projection.estimate(example(), {"dense": 3, "transposed": 1}, [0, 3])
        self.assertEqual(
            [c["timing_units"] for c in result["cases"]], [9, 0, 6, 3, 0, 2]
        )
        self.assertEqual(result["forwards_per_update"], 14)
        self.assertAlmostEqual(result["projected_ms_per_update"], 2.0)


@unittest.skipUnless(
    (projection.ROOT / projection.SUMMARY).is_file(), "Archive unavailable"
)
class TestArchive(unittest.TestCase):
    def test_projection(self):
        result = projection.archived()
        self.assertEqual(result["timed_updates"], 180)
        self.assertEqual(result["extra_recycles"], 254)
        self.assertEqual(sum(c["forwards"] for c in result["cases"]), 127712)
        self.assertAlmostEqual(result["projected_ms_per_update"], 103.8012051694923)
        self.assertAlmostEqual(
            result["projected_ms_per_update_without_checkpointing"], 77.59653509789044
        )

    def test_reject_different_attention_layout(self):
        saved = json.loads((projection.ROOT / "pair-layout-768.json").read_text())[
            "layout"
        ]
        row = next(
            r
            for r in saved["records"]
            if (r["family"], r["site"], r["edge"]) == ("msa", "tri_att_end", "in")
        )
        row["stride"][1:3] = row["stride"][2:0:-1]
        with self.assertRaises(ValueError):
            projection.sites_per_pass(saved)


if __name__ == "__main__":
    unittest.main()
