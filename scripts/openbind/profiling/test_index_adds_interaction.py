"""Exercise the four-job interaction and the required indexed additions receipts."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_adds_interaction as trial
from scripts.openbind.profiling import test_index_adds_check as fixture


class Interaction(unittest.TestCase):
    def test_identical_omissions(self):
        original = [[150.0] * 8 for _ in range(12)]
        fused = [[135.0] * 8 for _ in range(12)]
        indexed = [[147.0] * 8 for _ in range(12)]
        combined = [[132.0] * 8 for _ in range(12)]
        original[2][0] += 30.0
        indexed[2][4] += 30.0
        original[11][7] += 15.0
        # Only omission windows containing block 2 let the 15 s on rank 7
        # replace rank 0. Omit both adjacent blocks from every matrix.
        full, low, high = trial.interaction([original, fused], [indexed, combined])
        self.assertAlmostEqual(full, 0)
        self.assertAlmostEqual(low, -100)
        self.assertAlmostEqual(high, 0)

    def test_replay(self):
        spec = card.INDEX_ADDS
        timing, blocks = fixture.fixture(spec.jobs)
        scores = card.read(card.ROOT / trial.ADDS.quality)
        scores.update(
            smoke_job=9513,
            index_smoke_job=9721,
            combined_smoke_job=fixture.SMOKE,
            quality_job=spec.jobs[-1] + 1,
        )
        scores["pairs"][0].update(original_job=spec.jobs[0], fused_job=spec.jobs[1])
        files = {
            spec.timing + ".json": timing,
            spec.timing + "-blocks.json": blocks,
            spec.quality: scores,
        }
        allocations = card.allocations(card.ROOT)
        for i, k in enumerate(spec.jobs):
            allocations[k] = dict(allocations[trial.ADDS.jobs[i]], job=k)
        read = card.read
        with (
            patch.object(card, "allocations", lambda root: dict(allocations)),
            patch.object(
                card, "read", lambda p: files[p.name] if p.name in files else read(p)
            ),
        ):
            result = trial.report()
            self.assertIn("Fusion saved 339.5 ms", result)
            self.assertIn("12/12 blocks", result)
            self.assertIn("of GPU-active time", result)
            self.assertIn(
                "| 341–400 | 9.9209 | 9.5776 | +343.4 | +3.59% | +0.0 |", result
            )
            self.assertIn("Original had 1,440/1,440 batches ready", result)
            controls = result.split("## Sensitivity to the indexed control")[1]
            self.assertEqual(controls.count("/12]("), 3)
            for job in (9726, 9873, 9980):
                self.assertIn(f"| [{job}](", controls)
            self.assertNotIn("| [9725](", controls)
            self.assertIn("| +339.5 | +3.54% | [12/12]", controls)
            self.assertIn("453", result)
            for record, change in (
                (scores, dict(combined_smoke_job=9721)),
                (timing["fused"], dict(first_index_calls=0)),
                (blocks, dict(jobs=list(spec.jobs[::-1]))),
                (allocations[spec.jobs[-1]], dict(elapsed_s=5)),
            ):
                with (
                    self.subTest(change=change),
                    patch.dict(record, change),
                    self.assertRaises(ValueError),
                ):
                    trial.report()
