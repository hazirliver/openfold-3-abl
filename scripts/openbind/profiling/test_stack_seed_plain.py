"""Protect the unbatched seed-43 ordered-addition schedule and timing blocks."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import paired_blocks
from scripts.openbind.profiling import stack_seed_plain as trial
from scripts.openbind.profiling.test_stack_seed_plain_quality import JOBS, timing


def fixture(jobs=JOBS):
    pair = timing()
    pair["reference_job"] = jobs[0]
    roles = trial.quality.ROLES
    for role, job in zip(roles, jobs, strict=True):
        pair[role]["job"] = job
    means = [pair[k]["seconds_per_update"] for k in roles]
    blocks = [[[15 * sec] * 8 for _ in range(12)] for sec in means]
    return pair, dict(
        crop=768,
        jobs=list(jobs),
        train_seed=43,
        parent_job=9662,
        audit_job=9635,
        rank_seconds=blocks,
        **paired_blocks.summarize(blocks, means),
    )


class Standard(unittest.TestCase):
    def test_rehearsal(self):
        result = subprocess.check_output(
            [sys.executable, "-BS", "-m", trial.__name__, "worker-10"],
            cwd=trial.rerun.ROOT,
            text=True,
        )
        self.assertEqual(
            result.splitlines()[:2],
            [f"candidate {key} {i}" for i, key in enumerate(trial.reader.KEYS, 100)],
        )

    def test_no_submission_for_wrong_receipt(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(trial, "DIGEST", "a" * 64),
        ):
            with self.assertRaises(ValueError):
                trial.build(Path(tmp))
            self.assertEqual(list(Path(tmp).iterdir()), [])
        for worker, mode in (("worker-11", "check"), ("worker-2", "resume")):
            with self.assertRaises(ValueError):
                trial.run(worker, mode)

    def test_standard_export(self):
        pair, blocks = fixture()
        self.assertIs(pair, trial.validate(pair, *JOBS))
        self.assertIs(blocks, paired_blocks.verify(blocks, pair))
        cli = [
            sys.executable,
            "-BS",
            "-m",
            trial.__name__,
            "--validate",
            *map(str, JOBS),
        ]
        result = subprocess.check_output(cli, input=json.dumps(pair), text=True)
        self.assertEqual(json.loads(result), pair)
        with self.assertRaises(ValueError):
            trial.validate(pair, *reversed(JOBS))
        del blocks["audit_job"]
        with self.assertRaises(ValueError):
            paired_blocks.verify(blocks, pair)

    def test_mixed_arms(self):
        pair, blocks = fixture()
        for row, bad in (
            (pair, dict(receiver_loop=False)),
            (pair, dict(receiver_loop=True)),
            (pair, dict(parent_job=8051)),
            (pair, dict(reference_job=9310)),
            (pair, dict(audit_job=9634)),
            (pair["fused"], dict(first_clip_calls=1)),
            (pair["original"], dict(first_clip_calls=False)),
            (pair["original"], dict(timed_valid_tokens=810930)),
            (pair["fused"]["coverage"], dict(fused=76799)),
            (pair["comparison"], dict(matched_replay_ranks=7)),
        ):
            with self.subTest(change=bad), patch.dict(row, bad):
                with self.assertRaises(ValueError):
                    trial.validate(pair, *JOBS)
                with self.assertRaises(ValueError):
                    paired_blocks.verify(blocks, pair)

    def test_reject_inconsistent_measurements(self):
        pair, _ = fixture()
        for row, bad in (
            (pair["comparison"], dict(p95_saved_s=0.0)),
            (pair["comparison"], dict(mean_capped_norm_delta=-0.1)),
            (pair["comparison"], dict(max_abs_mean_loss_delta=-1)),
            (pair["comparison"], dict(max_abs_rank_preclip_delta=-1)),
            (pair["comparison"], dict(worst_step_largest_rank_delta=0.0)),
            (pair["comparison"], dict(mean_abs_rank_preclip_delta=0.0)),
            (pair["original"]["preclip"], dict(above_threshold=0)),
            (pair["fused"], dict(job=JOBS[0])),
            (pair["original"]["checkpoint"], dict(step=401)),
            (pair["fused"]["receiver"]["timed"], dict(ready=1441)),
            (pair["original"]["power"], dict(updates=1439)),
            (pair["original"]["telemetry"], dict(gpu=float("nan"))),
            (pair["original"], dict(name="unexpected")),
        ):
            with (
                self.subTest(change=bad),
                patch.dict(row, bad),
                self.assertRaises(ValueError),
            ):
                trial.validate(pair, *JOBS)
