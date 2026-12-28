"""Verify the 16-rank archive and an offline two-node additions rehearsal."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import adds16_transfer as transfer
from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import test_hopper_scorecard as fixture


class Transfer(unittest.TestCase):
    def test_archived_controls(self):
        records = transfer.history(card.ROOT)
        rows = transfer.spread(records)
        self.assertEqual(
            [row["jobs"] for row in rows],
            [(9552, 9627), (9552, 9888), (9627, 9888)],
        )
        self.assertEqual([row["faster"] for row in rows], [7, 8, 4])
        for row, saved in zip(rows, (39.9912, 12.2894, -27.7018), strict=True):
            self.assertAlmostEqual(row["saved_ms"], saved, places=4)
        history = transfer.report(history_only=True)
        self.assertIn("**40.0 ms/update**", history)
        self.assertIn("0.001531 selection", history)
        self.assertIn("0.007870 RMSD", history)
        self.assertNotIn("9954", history)

    def trial(self):
        spec = card.ADDS16
        timing, quality = fixture.block_pair_receipts(card.ROOT, spec)
        blocks = fixture.block_receipt(spec, timing)
        alloc = card.read(card.ROOT / card.ALLOCATIONS)
        jobs = [row for row in alloc["jobs"] if row["job"] < min(spec.jobs)]
        jobs += [
            dict(job=9954, ranks=16, elapsed_s=2350),
            dict(job=9955, ranks=16, elapsed_s=2397),
        ]
        files = {
            f"{spec.timing}.json": timing,
            f"{spec.timing}-blocks.json": blocks,
            spec.quality: quality,
            card.ALLOCATIONS: dict(alloc, jobs=jobs),
        }
        original = card.read
        self.enterContext(
            patch.object(
                card,
                "read",
                lambda p: files[p.name] if p.name in files else original(p),
            )
        )
        return timing, quality, blocks, jobs

    def test_weak_scaling(self):
        self.trial()
        result = transfer.report()
        self.assertIn("+213.1 | +2.16% | +2.00%", result)
        self.assertIn("Only 9955 is matched to [9954]", result)
        self.assertIn("454.0 → 888.5", result)
        self.assertIn("470.1 → 907.6", result)
        self.assertIn("−126.4 ms", result)
        self.assertEqual(result.count("[9954]("), 1)
        for job in (9552, 9627, 9888, 9955):
            self.assertIn(f"| [{job}]", result)

    def test_concurrent_windows_reselect_last_rank(self):
        timing, _, blocks, _ = self.trial()
        left = [[150.0] * 16 for _ in range(12)]
        right = [[135.0] * 16 for _ in range(12)]
        left[0][7] += 60  # rank 7 wins the five-block sum
        left[8][15] += 30  # rank 15 wins the last four
        right[3][5] += 180  # excluded from both subsets
        blocks["rank_seconds"] = [left, right]
        text = "\n".join(transfer._overlap((timing, None, blocks, None)))
        self.assertIn("| 341–400 | 10.5000 | 9.0000 | +1500.0 | +16.67% |", text)
        self.assertIn("| 221–235 and 341–400 | 10.8000 | 9.0000 |", text)
        self.assertEqual(text.count("Maximum wait"), 2)

    def test_changed_evidence(self):
        timing, quality, blocks, jobs = self.trial()
        for obj, change in (
            (timing, dict(schedule_job=9130)),
            (timing["original"], dict(timed_valid_tokens=810930)),
            (timing["fused"]["coverage"], dict(fused=76800)),
            (quality["pairs"][0], dict(fused_job=9955)),
            (blocks, dict(jobs=[9954, 9955])),
            (jobs[-1], dict(elapsed_s=1)),
        ):
            with (
                self.subTest(change=change),
                patch.dict(obj, change),
                self.assertRaises(ValueError),
            ):
                transfer.report()
