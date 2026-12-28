"""Exercise the offline geometry, coverage and replay checks for seed 43."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import index16_seed_smoke as seed
from scripts.openbind.profiling import verify_index_batch
from scripts.openbind.profiling.test_index16_proof import rows


class Export(unittest.TestCase):
    def setUp(self):
        prior = seed.pinned(
            seed.seed.PILOT.with_name("stack16-seed43-smoke.json"), seed.PLAIN
        )
        ranks = [rows(rank) for rank in range(16)]
        for rank, batch in enumerate(ranks):
            for i, item in enumerate(batch):
                item["indices"] = 486 + rank * 5 + i
        ranks[-1][-1]["indices"] = ranks[-1][-2]["indices"] = 12782
        ranks[0][0].update(helpers=6, reference_splits=6, batch_fallbacks=2)
        totals = [
            verify_index_batch.validate(batch, r) for r, batch in enumerate(ranks)
        ]
        index = {key: sum(row[key] for row in totals) for key in totals[0]}
        self.report = dict(
            prior,
            job=9900,
            reference_jobs=[9695],
            first_calls=6,
            index=index,
            per_rank=ranks,
        )
        audit = seed.pinned(seed.seed.PILOT, seed.AUDIT)
        del audit["receipt_sha256"]
        audit["prefix_heights_sha256"] = seed.stack_seed_audit._hash(
            [[r["indices"] for r in batch] for batch in ranks]
        )
        audit["receipt_sha256"] = seed.stack_seed_audit._hash(audit, canonical=True)
        self.pinned = patch.object(
            seed, "pinned", side_effect=lambda p, s: audit if s == seed.AUDIT else prior
        )

    def test_variable_helpers(self):
        with self.assertRaises(ValueError):
            seed.validate(self.report, 9900)
        with self.pinned:
            self.assertIs(seed.validate(self.report, 9900), self.report)
            for edits in (
                dict(job=9890),
                dict(first_calls=20),
                dict(reference_jobs=[9367]),
                dict(train_seed=42),
                dict(audit_job=8432),
                dict(matched_samples=79),
                dict(maximum_height=11495),
                dict(compiled_calls=2480),
            ):
                with self.subTest(fields=list(edits)), self.assertRaises(ValueError):
                    seed.validate(self.report | edits, 9900)

    def test_permuted_heights_preserve_totals(self):
        left, right = self.report["per_rank"][12][:2]
        left["indices"], right["indices"] = right["indices"], left["indices"]
        with self.pinned, self.assertRaises(ValueError):
            seed.validate(self.report, 9900)
