"""Exercise the preset timing criteria with the historical optimizer data."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_optimizer_interaction as trial
from scripts.openbind.profiling import test_hopper_scorecard as panels
from scripts.openbind.profiling import test_index_optimizer_check as fixture


class Interaction(unittest.TestCase):
    def test_checkpoint_screen(self):
        _, quality = panels.block_pair_receipts(card.ROOT, trial.NEW)
        read = card.read
        with patch.object(
            card, "read", lambda p: quality if p.name == trial.NEW.quality else read(p)
        ):
            text = trial.report(quality=True)
            self.assertIn("Selection improved on 3/5", text)
            self.assertIn("[+0.000810](index-optimizer-768-quality.json)", text)
            self.assertEqual(text.count("[9981](index-adds-768-pair.json) |"), 2)
            for row, change in (
                (quality, dict(train_seed=43)),
                (quality["pairs"][0], dict(batched_job=9491)),
                (quality["pairs"][0]["per_seed"][1], dict(delta=0)),
            ):
                with patch.dict(row, change), self.assertRaises(ValueError):
                    trial.report(quality=True)

    def test_timing_criteria(self):
        self.assertTrue(trial.qualifies(100, 10, 2222, 2200))
        self.assertFalse(trial.qualifies(99.999, 12, 2222, 2200))
        self.assertFalse(trial.qualifies(150, 9, 2222, 2200))
        self.assertFalse(trial.qualifies(150, 12, 2221, 2200))

    def test_replay(self):
        # Reusing 9490/9491 as measurements yields zero change in savings.
        timing, blocks = fixture.fixture()
        read = card.read
        record = read(card.ROOT / "stack-softmax-768-pair.json")
        files = {
            trial.NEW.timing + ".json": timing,
            trial.NEW.timing + "-blocks.json": blocks,
            "stack-softmax-768-pair.json": record,
        }
        allocations = card.allocations(card.ROOT)
        for job, ref in zip(trial.NEW.jobs, trial.OLD.jobs, strict=True):
            allocations[job] = dict(allocations[ref], job=job)
        with (
            patch.object(card, "allocations", lambda root: dict(allocations)),
            patch.object(
                card, "read", lambda p: files[p.name] if p.name in files else read(p)
            ),
        ):
            result = trial.report()
            self.assertIn("criteria for a repeat met", result)
            self.assertIn("**+0.0 ms/update** (+0.0 to +0.0", result)
            self.assertEqual(result.count("| +225.0 | +2.32% | +321.8 | [12/12]"), 2)
            self.assertIn("2302 → 2263 | +1.72%", result)
            self.assertIn("→ 10012 | −551.25 | −5.56%", result)
            self.assertIn(
                "[9626](stack-softmax-768-pair.json) → 10013 | −440.71", result
            )
            self.assertIn("464.84 | 91.80% | 507.2 | 5.41%", result)
            with patch.dict(allocations[10013], elapsed_s=2302):
                self.assertIn("criteria for a repeat missed", trial.report())
            for rec, change in (
                (blocks, dict(jobs=[10013, 10012])),
                (blocks, dict(faster_blocks=12.0)),
                (timing["batched"], dict(first_index_calls=0)),
                (record["fused"], dict(job=9627)),
                (allocations[10012], dict(elapsed_s=10)),
                (allocations[10013], dict(ranks=16)),
            ):
                with (
                    self.subTest(change=change),
                    patch.dict(rec, change),
                    self.assertRaises(ValueError),
                ):
                    trial.report()
            del allocations[10012]
            with self.assertRaises(ValueError):
                trial.report()
