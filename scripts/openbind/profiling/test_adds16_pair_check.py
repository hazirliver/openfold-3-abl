"""Use the archived two-node schedule to test additions reporting offline."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import adds16_pair_check as reader
from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import paired_blocks

JOBS = (9961, 9960)


def fixture(jobs=JOBS):
    stem = "group-index-batch-768-2x8-pair"
    row = card.read(card.ROOT / (stem + ".json"))
    blocks = card.read(card.ROOT / (stem + "-blocks.json"))
    blocks["jobs"] = list(jobs)
    del row["index_smoke_job"]
    row.update(additions_smoke_job=9953, trial_first=True)
    for old, name, job in zip(("control", "indexed"), reader.ROLES, jobs, strict=True):
        arm = row[name] = row.pop(old)
        del arm["first_index_calls"]
        arm["job"] = job
        arm["coverage"] = dict(
            ranks=16,
            updates=200,
            rank_updates=3200,
            forward=76800,
            recompute=76800,
            original=0,
            strided=0,
            contiguous=0,
            fused=0,
        )
        arm["coverage"][name] = 153600
    return row, blocks


class Checks(unittest.TestCase):
    def setUp(self):
        self.row, self.blocks = fixture()

    def test_roles(self):
        self.assertIs(reader.validate(self.row, JOBS), self.row)
        self.assertEqual(
            paired_blocks.verify(self.blocks, self.row)["faster_blocks"], 12
        )
        with self.assertRaises(ValueError):
            reader.validate(self.row, JOBS[::-1])
        with self.assertRaises(ValueError):
            reader.base.validate(self.row)

    def test_schedule(self):
        for target, change in (
            (self.row, dict(train_seed=43)),
            (self.row, dict(trial_first=1)),
            (self.row, dict(schedule_job=9130)),
            (self.row, dict(parent_job=8529)),
            (self.row, dict(additions_smoke_job=9513)),
            (self.row["fused"], dict(timed_valid_tokens=1623053)),
            (self.row["comparison"], dict(matched_replay_ranks=15)),
            (self.row["original"]["coverage"], dict(rank_updates=1600)),
            (self.row["original"]["coverage"], dict(fused=False)),
            (self.row["fused"]["coverage"], dict(original=1, fused=153599)),
            (self.row["fused"]["receiver"]["timed"], dict(deliveries=2879)),
        ):
            with self.subTest(fields=list(change)), patch.dict(target, change):
                with self.assertRaises(ValueError):
                    reader.validate(self.row, JOBS)
                with self.assertRaises(ValueError):
                    paired_blocks.verify(self.blocks, self.row)

    def test_sums(self):
        self.blocks["rank_seconds"][1][10][15] += 5
        with self.assertRaises(ValueError):
            paired_blocks.verify(self.blocks, self.row)
        with self.assertRaises(ValueError):
            reader.validate(self.row | {"identifier": "extra"}, JOBS)
        self.row["comparison"]["p95_saved_s"] += 0.1
        with self.assertRaises(ValueError):
            reader.validate(self.row, JOBS)
