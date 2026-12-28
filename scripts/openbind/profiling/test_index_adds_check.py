"""Check the single-node indexed additions pair against the archived 9518/9519 data."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index_adds_check as reader
from scripts.openbind.profiling import paired_blocks

SMOKE = reader.pair.SMOKE_JOB
JOBS = (SMOKE + 1, SMOKE + 2)


def fixture(jobs=JOBS):
    record = reader.card.read(reader.REFERENCE)
    record.update(index_smoke_job=9721, combined_smoke_job=SMOKE)
    for role, job in zip(("original", "fused"), jobs, strict=True):
        record[role].update(job=job, first_index_calls=8, first_batch_checks=4)
    blocks = reader.card.read(
        reader.REFERENCE.with_name("stack-adds-768-pair-blocks.json")
    )
    blocks["jobs"] = list(jobs)
    return record, blocks


class Checks(unittest.TestCase):
    def setUp(self):
        self.record, self.blocks = fixture()

    def cli(self, payload, *options):
        with (
            patch.object(sys, "argv", [reader.__name__, *map(str, JOBS), *options]),
            patch.object(sys, "stdin", io.StringIO(payload)),
            redirect_stdout(io.StringIO()) as out,
        ):
            reader.main()
        return json.loads(out.getvalue())

    def test_arms(self):
        self.assertIs(reader.validate(self.record, JOBS), self.record)
        self.assertEqual(self.cli(json.dumps(self.record)), self.record)
        self.assertEqual(
            paired_blocks.verify(self.blocks, self.record)["faster_blocks"], 12
        )
        for smoke in (0, 9956, JOBS[0], float(SMOKE)):
            with (
                self.subTest(smoke=smoke),
                patch.object(reader.pair, "SMOKE_JOB", smoke),
                patch.dict(self.record, combined_smoke_job=smoke),
                self.assertRaises(ValueError),
            ):
                reader.validate(self.record, JOBS)
        for jobs in (
            JOBS[::-1],
            (SMOKE, JOBS[1]),
            (JOBS[0],) * 2,
            (float(JOBS[0]), JOBS[1]),
        ):
            with self.subTest(jobs=jobs), self.assertRaises(ValueError):
                reader.validate(fixture(jobs)[0], jobs)
        with self.assertRaises(ValueError):
            self.cli('{"job":0,"job":1}')

    def test_workload(self):
        row = self.record
        for target, change in (
            (row, dict(reference_job=9518)),
            (row, dict(smoke_job=9721)),
            (row, dict(index_smoke_job=9513)),
            (row, dict(combined_smoke_job=SMOKE - 1)),
            (row, dict(receiver_loop=False)),
            (row, dict(world_size=16)),
            (row["comparison"], dict(compiled_calls_per_run=102400)),
            (row["comparison"], dict(matched_replay_ranks=7)),
            (row["comparison"], dict(matched_rank_heights=1600.0)),
            (row["comparison"], dict(graphs_per_rank=True)),
            (row["original"]["coverage"], dict(original=76799, fused=1)),
            (row["fused"]["coverage"], dict(forward=38399)),
            (row["fused"]["coverage"], dict(strided=False)),
            (row["original"]["receiver"]["timed"], dict(deliveries=1439)),
            (row["fused"]["receiver"]["warmup"], dict(ready=161)),
            (row["original"]["checkpoint"], dict(step=399)),
            (row["fused"]["checkpoint"], dict(lr=0.1)),
        ):
            with (
                self.subTest(change=change),
                patch.dict(target, change),
                self.assertRaises(ValueError),
            ):
                reader.validate(row, JOBS)
        for role in ("original", "fused"):
            for change in (
                dict(first_index_calls=0),
                dict(first_batch_checks=4.0),
                dict(first_clip_calls=0),
                dict(timed_valid_tokens=820614),
                dict(job=SMOKE),
            ):
                with (
                    self.subTest(role=role, change=change),
                    patch.dict(row[role], change),
                    self.assertRaises(ValueError),
                ):
                    reader.validate(row, JOBS)

    def test_metrics(self):
        row = self.record
        arm, cmp = row["original"], row["comparison"]
        for target, change in (
            (arm, dict(valid_tokens_per_second=500)),
            (arm, dict(crops_per_second=1)),
            (arm, dict(timed_seconds=1800)),
            (arm, dict(all_updates_seconds=arm["timed_seconds"])),
            (arm, dict(peak_allocated_bytes=0)),
            (arm["power"], dict(intervals_near=-1)),
            (arm["power"], dict(full_near_limit=arm["power"]["samples"])),
            (arm["telemetry"], dict(tokens_j=1)),
            (arm["telemetry"], dict(gpu=float("nan"))),
            (arm["preclip"], dict(above_threshold=0)),
            (arm["preclip"], dict(threshold=11)),
            (arm["loss"], dict(mean=1)),
            (arm["loss"], dict(p95=3)),
            (arm["loss"], dict(last20=1)),
            (cmp, dict(speedup=1)),
            (cmp, dict(throughput_pct=0)),
            (cmp, dict(p95_saved_s=0)),
            (cmp, dict(seconds_saved_per_update=0)),
            (cmp, dict(all_updates_saved_s=0)),
            (cmp, dict(max_abs_mean_loss_delta=0)),
            (cmp, dict(mean_abs_mean_loss_delta=0)),
            (cmp, dict(worst_step=401)),
            (cmp, dict(worst_step_largest_rank_delta=0)),
            (cmp, dict(mean_capped_norm_delta=0)),
            (cmp, dict(max_abs_rank_preclip_delta=0)),
            (cmp, dict(max_abs_rank_preclip_delta=200)),
        ):
            with (
                self.subTest(change=change),
                patch.dict(target, change),
                self.assertRaises(ValueError),
            ):
                reader.validate(row, JOBS)

    def test_blocks(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "timing.json"
        path.write_text(json.dumps(self.record))
        args = ("--blocks", str(path))
        self.assertEqual(self.cli(json.dumps(self.blocks), *args), self.blocks)
        for change in (
            dict(jobs=list(reversed(JOBS))),
            dict(jobs=list(map(float, JOBS))),
            dict(train_seed=43),
            dict(faster_blocks=11),
            dict(faster_blocks=12.0),
            dict(crop=768.0),
            dict(omissions=[]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.cli(json.dumps(self.blocks | change), *args)
        self.blocks["rank_seconds"][1][-1][7] += 1
        with self.assertRaises(ValueError):
            self.cli(json.dumps(self.blocks), *args)
        path.write_text(json.dumps(self.record | dict(index_smoke_job=9513)))
        with self.assertRaises(ValueError):
            self.cli(json.dumps(fixture()[1]), *args)
