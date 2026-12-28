"""Check paired timing, activity and evaluator sensitivity for two training seeds."""

import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import stack_seed_report as report
from scripts.openbind.profiling.test_hopper_scorecard import block_pair_receipts, write
from scripts.openbind.profiling.test_stack_seed_plain import fixture


class Additions(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for stem in ("stack-adds-768", card.LOOP_ADDS):
            for name in ("pair", "pair-blocks", "quality"):
                file = f"{stem}-{name}.json"
                write(self.root / file, card.read(card.ROOT / file))

    def test_seed_effects(self):
        page = report.report(self.root)
        self.assertIn("43 | Batched | Pending", page)
        self.assertIn("+3.88%", page)
        self.assertIn("11.2% → 12.0%", page)
        self.assertIn("-0.001259 to -0.000453", page)
        self.assertIn("-0.000989 to +0.000269", page)
        self.assertEqual(report.sensitivity([0, 0, 0, 0, 1]), (0, 0.25))

    def repeat(self):
        audit = dict(
            seed=43,
            ranks=8,
            audit384=9634,
            audit768=9635,
            epochs=2,
            samples_per_epoch=1600,
            matched_across_crops=3200,
            matched_seed_bridge=1600,
            **{
                k + "_sha256": "a" * 64
                for k in (
                    "audit384",
                    "audit768",
                    "ordered_draws",
                    "heights",
                    "prefix_heights",
                    "recycles",
                )
            },
        )
        parent = dict(
            audit,
            parent_job=9700,
            matched_parent_samples=1600,
            replay_ranks=8,
            parent_recycles_sha256="b" * 64,
            checkpoint_sha256="c" * 64,
        )
        write(self.root / "stack-seed43-audits.json", audit)
        write(self.root / "stack-seed43-parent.json", parent)
        fields = dict(
            train_seed=43,
            parent_job=9700,
            audit384_job=9634,
            audit_job=9635,
            dispatch_reference=9310,
            reference_job=9701,
            smoke_job=9513,
        )

        def file(stem, name):
            return self.root / f"{stem}-{name}.json"

        pair, blocks, scores = [
            card.read(file(card.LOOP_ADDS, name))
            for name in ("pair", "pair-blocks", "quality")
        ]
        pair.update(fields)
        scores.update(fields, quality_job=9703)
        blocks.update(train_seed=43, parent_job=9700, jobs=[9701, 9702])
        for key, job in zip(card.ADD_ROLES, blocks["jobs"], strict=True):
            pair[key]["job"] = job
            scores["pairs"][0][key + "_job"] = job
        write(file(card.SEED_ADDS, "pair"), pair)
        write(file(card.SEED_ADDS, "pair-blocks"), blocks)
        self.assertIn("| 9701 → 9702 | Pending", report.report(self.root))
        write(file(card.SEED_ADDS, "quality"), scores)
        return blocks, scores

    def test_cross_check(self):
        blocks, scores = self.repeat()
        self.assertIn("9701 → 9702 | [9703]", report.report(self.root))
        for name, data, change in (
            ("pair-blocks", blocks, dict(parent_job=9702)),
            ("quality", scores, dict(train_seed=42)),
        ):
            path = self.root / f"{card.SEED_ADDS}-{name}.json"
            write(path, data | change)
            with self.assertRaises(ValueError):
                report.report(self.root)
            write(path, data)

    def test_four_pairs(self):
        spec = card.PLAIN_ADDS
        for name in (
            "stack-seed43-audits.json",
            "stack-seed43-parent.json",
            *(f"{card.SEED_ADDS}-{n}.json" for n in ("pair", "pair-blocks", "quality")),
        ):
            write(self.root / name, card.read(card.ROOT / name))
        pair, blocks = fixture(spec.jobs)
        write(self.root / f"{spec.timing}.json", pair)
        self.assertNotIn("9939 → 9940", report.report(self.root))
        blockfile = self.root / f"{spec.timing}-blocks.json"
        write(blockfile, blocks)
        page = report.report(self.root)
        self.assertIn("43 | Standard | [9939 → 9940]", page)
        self.assertIn("9939 → 9940 | Pending", page)
        self.assertIn("both optimizers on both training seeds", page)
        self.assertIn("+22.8 ms/update on seed 42 (+8.5 to +49.8)", page)
        self.assertIn("+0.0 ms/update on seed 43 (-21.6 to +17.6)", page)
        self.assertIn("515.9 → 519.9 | 516.8 → 515.1", page)
        self.assertNotIn(card.ALLOCATIONS, page)
        _, scores = block_pair_receipts(self.root, spec)
        write(self.root / spec.quality, scores)
        rows = [v for j, v in card.allocations(card.ROOT).items() if j < 9939]
        rows.extend(
            dict(job=job, ranks=8, elapsed_s=seconds)
            for job, seconds in zip(spec.jobs, (2310, 2200), strict=True)
        )
        write(self.root / card.ALLOCATIONS, dict(version=1, jobs=rows))
        page = report.report(self.root)
        self.assertIn("9939 → 9940 | [9942]", page)
        self.assertIn("[+5.00%](scorecard-allocations.json)", page)
        self.assertIn("full job increased in 4/4", page)
        self.assertIn("1,631,544 valid tokens per arm", page)
        self.assertIn("4,606 → 4,431 | +3.95% | 24/24", page)
        self.assertIn("464.5 → 481.9 | +3.74% | 4,544 → 4,405 | +3.16%", page)
        for name, invalid in (
            (spec.quality, scores | dict(receiver_loop=True)),
            (blockfile.name, blocks | dict(audit_job=9634)),
            (card.ALLOCATIONS, dict(version=1, jobs=rows[:-1])),
        ):
            path = self.root / name
            saved = path.read_bytes()
            write(path, invalid)
            with self.subTest(name=name), self.assertRaises(ValueError):
                report.report(self.root)
            path.write_bytes(saved)

    def test_orphan_and_counter(self):
        spec = card.PLAIN_ADDS
        pair, blocks = fixture(spec.jobs)
        write(self.root / f"{spec.timing}-blocks.json", blocks)
        with self.assertRaises(ValueError):
            report.report(self.root)
        pair["fused"]["power"]["mean_counter_w"] = 690
        write(self.root / f"{spec.timing}.json", pair)
        with self.assertRaises(ValueError):
            report.report(self.root)
