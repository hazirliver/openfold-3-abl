"""Use the optimizer and indexed reference exports to test the shared checks."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_optimizer_check as check
from scripts.openbind.profiling import paired_blocks

SPEC = card.INDEX_OPTIMIZER
JOBS = SPEC.jobs


def fixture(jobs=JOBS):
    root = card.ROOT
    row = card.read(root / "stack-optimizer-768-pair.json")
    row.update(index_smoke_job=9721, combined_smoke_job=9968, optimizer_smoke_job=10011)
    for role, job in zip(SPEC.roles, jobs, strict=True):
        coverage = card.read(root / "index-adds-768-pair.json")["fused"]["coverage"]
        row[role].update(
            job=job, coverage=coverage, first_index_calls=8, first_batch_checks=4
        )
    blocks = card.read(root / "stack-optimizer-768-pair-blocks.json")
    blocks["jobs"] = list(jobs)
    return row, blocks


class Checks(unittest.TestCase):
    def test_read(self):
        data, blocks = fixture()
        self.assertIs(check.validate(data, list(JOBS)), data)
        card.timing(SPEC, 768, data)
        self.assertEqual(paired_blocks.verify(blocks, data)["faster_blocks"], 12)
        blocks["jobs"].reverse()
        with self.assertRaises(ValueError):
            paired_blocks.verify(blocks, data)

    def test_bind_roles(self):
        for jobs in (JOBS[::-1], (10010, 10011), (10012.0, 10013), (12000, 12001)):
            with self.subTest(jobs=jobs), self.assertRaises(ValueError):
                check.validate(fixture(jobs)[0], jobs)
        data, _ = fixture()
        a, b = data["compiled"], data["batched"]
        for target, change in (
            (data, dict(optimizer_smoke_job=9968)),
            (data, dict(combined_smoke_job=9721)),
            (data, dict(smoke_job=9513)),
            (a, dict(first_clip_calls=False)),
            (a, dict(first_index_calls=0)),
            (b, dict(first_clip_calls=0)),
            (b, dict(first_batch_checks=3)),
            (a["coverage"], dict(fused=0, original=76800)),
            (b["coverage"], dict(recompute=38399)),
            (a["receiver"]["timed"], dict(deliveries=1439)),
            (b["checkpoint"], dict(adam_slots=0)),
            (a["power"], dict(mean_counter_w=999)),
            (b["telemetry"], dict(gpu=float("inf"))),
            (data["comparison"], dict(matched_replay_ranks=7)),
            (data["comparison"], dict(max_abs_rank_preclip_delta=0)),
        ):
            with (
                self.subTest(change=change),
                patch.dict(target, change),
                self.assertRaises(ValueError),
            ):
                card.timing(SPEC, 768, data)

    def test_panel(self):
        row = card.read(card.ROOT / "stack-optimizer-768-quality.json")
        row.update(
            index_smoke_job=9721,
            combined_smoke_job=9968,
            optimizer_smoke_job=10011,
            quality_job=12000,
        )
        pair = row["pairs"][0]
        pair.update(compiled_job=JOBS[0], batched_job=JOBS[1])
        self.assertEqual(
            card.panel(SPEC, 768, row),
            (pair["selection"]["delta"], pair["rmsd"]["delta"]),
        )
        with patch.dict(row, optimizer_smoke_job=9968), self.assertRaises(ValueError):
            card.panel(SPEC, 768, row)
