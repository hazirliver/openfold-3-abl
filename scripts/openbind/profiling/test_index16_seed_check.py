"""Reject mixed schedules, swapped roles and inconsistent 16-rank totals."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index16_seed_check as reader
from scripts.openbind.profiling import paired_blocks, test_hopper_scorecard

JOBS = (9902, 9901)


def fixture(jobs=JOBS, helpers=6):
    row = card.read(card.ROOT / (card.SEED_OPT16.timing + ".json"))
    del row["optimizer_smoke_job"]
    row["index_smoke_job"] = 9891
    for i, (src, dst) in enumerate(
        zip(card.SEED_OPT16.roles, card.INDEX16.roles, strict=True)
    ):
        arm = row[dst] = row.pop(src)
        del arm["first_clip_calls"]
        arm.update(
            job=jobs[i],
            first_index_completed=1,
            first_index_groups=helpers // 2,
            first_index_splits=helpers,
            first_index_calls=i * helpers,
            first_batch_checks=i * helpers // 2,
        )
    spec = card.INDEX16._replace(jobs=jobs)
    blocks = test_hopper_scorecard.block_receipt(spec, row)
    blocks.update(train_seed=43, parent_job=8529, audit_job=9673)
    return row, blocks


class Checks(unittest.TestCase):
    def setUp(self):
        self.row, self.blocks = fixture()
        self.enterContext(patch.object(reader.pair, "evidence", return_value=6))

    def test_roles(self):
        self.assertIs(reader.validate(self.row, JOBS), self.row)
        with self.assertRaises(ValueError):
            reader.validate(self.row, JOBS[::-1])
        with self.assertRaises(ValueError):
            reader.base.validate(self.row)
        with self.assertRaises(ValueError):
            reader.validate(fixture(helpers=20)[0], JOBS)
        routes = [
            ("baseline", "candidate-scale-control"),
            ("candidate", "candidate-scale-indexed"),
        ]
        plan = dict(
            crop=768,
            case="stack16-index",
            train_seed=43,
            parent_job=8529,
            audit_job=9673,
            jobs=[[*r, "off"] for r in reversed(routes)],
        )
        self.assertEqual(paired_blocks._reader(plan)[2], routes)
        with self.assertRaises(ValueError):
            paired_blocks._reader(plan | dict(jobs=plan["jobs"][::-1]))

    def test_schedule(self):
        self.assertEqual(
            paired_blocks.verify(self.blocks, self.row)["faster_blocks"], 12
        )
        for target, change in (
            (self.row, dict(train_seed=42)),
            (self.row, dict(schedule_job=9007)),
            (self.row, dict(parent_job=8433)),
            (self.row, dict(index_smoke_job=9887)),
            (self.row, dict(same_pair_placement=False)),
            (self.row["control"], dict(first_index_calls=6)),
            (self.row["control"], dict(first_index_completed=True)),
            (self.row["indexed"], dict(first_batch_checks=2)),
            (self.row["indexed"], dict(timed_valid_tokens=1611690)),
            (self.row["comparison"], dict(matched_replay_ranks=15)),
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
