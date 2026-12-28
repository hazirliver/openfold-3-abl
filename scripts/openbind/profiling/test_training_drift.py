"""Test missing heads, rank-major indexing and exact comparison boundaries."""

import unittest

from scripts.openbind.profiling import training_drift as drift


class Trajectories(unittest.TestCase):
    def test_optional_confidence_heads(self):
        batch = dict(
            pdb_id="private",
            preferred_chain_or_interface="private",
            crop_sha256="private",
            valid_tokens=16,
            recycles=2,
            components=dict.fromkeys(drift.COMPONENTS[5:], 0.25),
            grad_norm=3.0,
        )
        row = dict(finite=True, microbatches=[batch], loss=0.25, grad_norm=3.0, lr=0.1)
        _, metrics = drift.component(row)
        self.assertEqual(metrics[:5], [None] * 5)
        self.assertEqual(metrics[-2:], [0.25, 3.0])
        self.assertNotIn("private", metrics)
        for key in ("loss", "grad_norm", "finite"):
            with self.assertRaises(ValueError):
                drift.component(dict(row, **{key: 0}))
        batch["components"]["plddt_loss"] = 0.25
        with self.assertRaises(ValueError):
            drift.component(row)

    def test_rank_major_and_clips(self):
        control = [[1.0] * len(drift.METRICS) for _ in range(1600)]
        control[8][0] = None
        trial = [row[:] for row in control]
        trial[200][0] = 3
        trial[201][-1] = 10
        trial[1599][-1] = 11
        result = drift.differences(control, trial)
        self.assertEqual(result["clip_changes"], 1)
        plddt = result["metrics"]["plddt_loss"]
        self.assertEqual(plddt["samples"], 1599)
        self.assertEqual(plddt["first_changed"], 1)
        self.assertEqual(plddt["first_present"], 8)
        self.assertEqual((plddt["peak_rank"], plddt["peak_step"]), (1, 201))
        norm = result["metrics"]["norm"]
        self.assertEqual((norm["peak_rank"], norm["peak_step"]), (7, 400))
        self.assertEqual(norm["first_changed"], 0)
        peak = result["largest_norm_difference"]
        self.assertEqual([r["step"] for r in peak], [398, 399, 400])
        self.assertEqual(peak[-1]["trial"]["norm"], 11)
        trial[0][-1] = 20
        peak = drift.differences(control, trial)["largest_norm_difference"]
        self.assertEqual([r["step"] for r in peak], [201, 202, 203])
        trial[8][0] = 0
        with self.assertRaises(ValueError):
            drift.differences(control, trial)
