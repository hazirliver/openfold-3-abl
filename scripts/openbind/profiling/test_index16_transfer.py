"""Exercise the indexing report with archived controls and a synthetic trial."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index16_transfer as report
from scripts.openbind.profiling import test_hopper_scorecard as fixtures


class Transfer(unittest.TestCase):
    def setUp(self):
        spec = card.INDEX16
        timing, quality = fixtures.index16_receipts()
        blocks = fixtures.block_receipt(spec, timing)
        allocations = card.read(card.ROOT / card.ALLOCATIONS)
        allocations["jobs"] = [
            row for row in allocations["jobs"] if row["job"] < 9888
        ] + [
            dict(job=9888, ranks=16, elapsed_s=2400),
            dict(job=9889, ranks=16, elapsed_s=2300),
            dict(job=9892, ranks=16, elapsed_s=2340),
            dict(job=9893, ranks=16, elapsed_s=2380),
        ]
        self.files = {
            f"{spec.timing}.json": timing,
            f"{spec.timing}-blocks.json": blocks,
            spec.quality: quality,
            card.ALLOCATIONS: allocations,
        }
        spec = card.SEED_INDEX16
        timing, quality = fixtures.index16_receipts(spec)
        self.files[f"{spec.timing}.json"] = timing
        self.files[f"{spec.timing}-blocks.json"] = fixtures.block_receipt(spec, timing)
        self.files[spec.quality] = quality
        original = card.read

        def read(path):
            return self.files[path.name] if path.name in self.files else original(path)

        self.enterContext(patch.object(card, "read", read))

    def test_order_and_hardware(self):
        rows = [
            line
            for line in report.report().splitlines()
            if line.startswith(("| 1×8", "| 2×8"))
        ]
        self.assertEqual(len(rows), 5)
        for row, (jobs, time, hardware) in zip(
            rows,
            (
                (
                    "9725 → 9726",
                    "+227.1 | +2.34% | +1.77% | +295.9",
                    "+217.3 | +1.82 | +8.41 | −0.51",
                ),
                (
                    "9874 → 9873",
                    "+169.4 | +1.74% | +1.32% | +136.5",
                    "+142.0 | +1.47 | +6.93 | +0.85",
                ),
                (
                    "9783 → 9784",
                    "+213.6 | +2.17% | +1.65% | +200.5",
                    "+197.6 | +1.10 | +8.53 | +0.84",
                ),
                (
                    "9888 → 9889",
                    "+245.9 | +2.51% | +4.35% | +184.0",
                    "+245.9 | +0.85 | +9.25 | +0.37",
                ),
                (
                    "9893 → 9892",
                    "+260.8 | +2.62% | +1.71% | +303.1",
                    "+260.8 | +0.40 | +9.47 | −0.16",
                ),
            ),
            strict=True,
        ):
            self.assertIn(jobs, row)
            self.assertIn(time, row)
            self.assertIn(hardware, row)

    def test_recompute_blocks_and_selection(self):
        rows = [
            line for line in report.report().splitlines() if line.startswith("| [9")
        ]
        self.assertEqual(len(rows), 5)
        for row, (job, ms, wins, selection, rmsd, omit) in zip(
            rows,
            (
                (
                    "9552",
                    "+285.9",
                    11,
                    "−0.001020",
                    "+0.008564",
                    "−0.001351 to −0.000181",
                ),
                (
                    "9627",
                    "+245.9",
                    11,
                    "−0.001221",
                    "+0.003886",
                    "−0.001567 to −0.000340",
                ),
                (
                    "9888",
                    "+245.9",
                    12,
                    "−0.001221",
                    "+0.003886",
                    "−0.001567 to −0.000340",
                ),
                (
                    "9702",
                    "+260.8",
                    9,
                    "−0.000712",
                    "−0.009526",
                    "−0.000956 to −0.000473",
                ),
                (
                    "9893",
                    "+260.8",
                    12,
                    "−0.000712",
                    "−0.009526",
                    "−0.000956 to −0.000473",
                ),
            ),
            strict=True,
        ):
            for value in (job, ms, f"{wins}/12", selection, rmsd, omit):
                self.assertIn(value, row)

    def test_combined_elapsed_times(self):
        page = report.report()
        self.assertIn("3,234,743 valid tokens in 360 timed updates", page)
        self.assertIn("10.142 → 9.889 s or 886.0 → 908.7 valid tokens/s", page)
        self.assertIn("4,780 → 4,640 s (+3.02% throughput)", page)

    def test_reject_invalid_receipts(self):
        spec = card.INDEX16
        second = card.SEED_INDEX16
        for part, change in (
            (self.files[f"{spec.timing}.json"], dict(audit_job=8431)),
            (self.files[spec.quality]["pairs"][0], dict(indexed_job=9888)),
            (self.files[f"{spec.timing}-blocks.json"], dict(faster_blocks=11)),
            (self.files[f"{second.timing}.json"], dict(train_seed=42)),
            (self.files[f"{second.timing}-blocks.json"], dict(jobs=[9892, 9893])),
            (self.files[second.quality], dict(index_smoke_job=9887)),
            (self.files[card.ALLOCATIONS]["jobs"][-1], dict(elapsed_s=1800)),
        ):
            with (
                self.subTest(change=change),
                patch.dict(part, change),
                self.assertRaises(ValueError),
            ):
                report.report()

    def test_only_matching_schedules(self):
        name = "stack16-delivery-768.json"
        data = card.read(card.ROOT / name)
        self.files[name] = data | dict(schedule_job=9130)
        with self.assertRaises(ValueError):
            report.report()
