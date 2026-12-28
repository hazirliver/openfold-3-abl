"""Exercise role order and coverage with an archived seed-43 indexing fixture."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_optimizer_seed_check as check
from scripts.openbind.profiling import paired_blocks

JOBS = (12302, 12301)


def fixture():
    spec = card.SEED_INDEX
    record = card.read(card.ROOT / (spec.timing + ".json"))
    blocks = card.read(card.ROOT / (spec.timing + "-blocks.json"))
    template = card.read(card.ROOT / "index-optimizer-768-pair.json")
    record.update(
        trial_first=True,
        reference_job=JOBS[0],
        index_smoke_job=record.pop("smoke_job"),
        combined_smoke_job=9968,
        optimizer_smoke_job=10011,
    )
    for i, (old, new) in enumerate(zip(spec.roles, check.ROLES, strict=True)):
        row = record[new] = record.pop(old)
        row.update(
            job=JOBS[i],
            first_index_calls=24,
            first_batch_checks=12,
            first_clip_calls=i,
            coverage=template[new]["coverage"],
        )
    blocks["jobs"] = list(JOBS)
    blocks["audit_job"] = 9635
    return record, blocks


class SeedCheck(unittest.TestCase):
    def test_roundtrip(self):
        record, blocks = fixture()
        self.assertIs(check.validate(record, JOBS), record)
        self.assertEqual(paired_blocks.verify(blocks, record)["jobs"], list(JOBS))

    def test_route(self):
        record, _ = fixture()
        for jobs in (
            JOBS[::-1],
            (JOBS[0], 10036),
            (JOBS[0], JOBS[0]),
            (float(JOBS[0]), JOBS[1]),
        ):
            with self.subTest(jobs=jobs), self.assertRaises(ValueError):
                check.validate(record, jobs)
        for key, value in (
            ("reference_job", 9310),
            ("parent_job", 8529),
            ("audit_job", 8050),
            ("dispatch_reference", JOBS[0]),
            ("audit384_job", 8502),
            ("train_seed", 42),
            ("trial_first", 1),
            ("index_smoke_job", 9968),
            ("combined_smoke_job", 9721),
            ("optimizer_smoke_job", 10010),
            ("receiver_loop", True),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check.validate(record | {key: value}, JOBS)

    def test_damaged(self):
        row, _ = fixture()
        a, b = row["compiled"], row["batched"]
        for target, change in (
            (a, dict(first_index_calls=8)),
            (b, dict(first_batch_checks=4)),
            (b, dict(first_index_completed=True)),
            (a, dict(first_index_groups=4)),
            (b, dict(first_index_splits=24.0)),
            (b, dict(first_clip_calls=0)),
            (a, dict(timed_valid_tokens=810930)),
            (b, dict(job=12302)),
            (a["coverage"], dict(fused=0)),
            (b["coverage"], dict(recompute=38399)),
            (b["receiver"]["timed"], dict(deliveries=1439)),
            (row["comparison"], dict(matched_samples=1599)),
            (row["comparison"], dict(matched_replay_ranks=7)),
            (row["comparison"], dict(throughput_pct=0)),
            (row["comparison"], dict(compiled_calls_per_run=51199)),
        ):
            with (
                self.subTest(change=change),
                patch.dict(target, change),
                self.assertRaises(ValueError),
            ):
                check.validate(row, JOBS)
