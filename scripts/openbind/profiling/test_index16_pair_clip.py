"""Offline 16-rank norm, receipt and stage checks for indexed training."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

from scripts.openbind.profiling import hopper_tails as tails
from scripts.openbind.profiling import index16_pair_clip as clips
from scripts.openbind.profiling import test_index16_pair as fixtures
from scripts.openbind.profiling.test_graph_depth import replaced


def synthetic():
    record = clips.card.read(clips.card.ROOT / "stack16-optimizer-768.json")
    record["index_smoke_job"] = 9887
    del record["optimizer_smoke_job"]
    runs = []
    for i, (job, name, prior) in enumerate(
        zip(clips.JOBS, clips.ROLES, ("compiled", "batched"), strict=True)
    ):
        arm = record[name] = record.pop(prior)
        del arm["first_clip_calls"]
        arm.update(job=job, first_index_calls=i * 20)
        # The final rank at the final update must contribute to the indexed side.
        batch = {
            step: [dict(grad_norm=2.0, components=dict(loss=0.5)) for _ in range(16)]
            for step in range(201, 401)
        }
        batch[201][0]["grad_norm"] = (10.0, 9.0)[i]
        batch[201][1]["grad_norm"] = (18.0, 7.0)[i]
        batch[201][2]["grad_norm"] = (22.0, 12.0)[i]
        batch[400][15]["grad_norm"] = (6.0, 35.0)[i]
        batch[400][15]["components"]["loss"] = (0.5, 1.5)[i]
        means = {s: fmean(x["components"]["loss"] for x in b) for s, b in batch.items()}
        arm["preclip"] = tails.stats(tails.norms(batch, 16))
        arm["mean_preclip_grad_norm"] = arm["preclip"]["mean"]
        arm["max_preclip_grad_norm"] = arm["preclip"]["maximum"]
        runs.append(
            (
                dict(world_size=16, finite=True),
                batch,
                means,
                list(range(221, 401)),
                dict.fromkeys(batch, 1.0),
            )
        )
    values = tails.compare_samples(runs[0][1], runs[1][1], 16)
    record["comparison"].update(
        mean_abs_mean_loss_delta=values["mean_absolute_loss_delta"],
        max_loss_delta=abs(values["worst_update"]["loss_delta"]),
        largest_changes=values["largest_changes"],
        mean_capped_norm_delta=values["candidate"]["mean_capped"]
        - values["control"]["mean_capped"],
    )
    return record, runs


class Clip(unittest.TestCase):
    def setUp(self):
        self.record, self.runs = synthetic()
        original = clips.card.read

        def read(path):
            if path.name == clips.STEM + ".json":
                return self.record
            return original(path)

        self.enterContext(patch.object(clips.card, "read", read))
        self.row = clips._summarize(self.record, self.runs)

    def test_groups(self):
        row = clips.check(self.row)
        self.assertEqual(row["both_clipped"], 1)
        self.assertEqual(row["shared_unclipped"], 3197)
        self.assertEqual(row["clip_disagreements"], 2)
        self.assertEqual(row["groups"]["indexed_only"]["maximum"], 29.0)
        self.assertEqual(row["mean_abs_rank_preclip_delta"], 51 / 3200)
        self.assertEqual(row["mean_abs_rank_capped_delta"], 8 / 3200)
        self.assertEqual(row["mean_abs_rank_loss_delta"], 1 / 3200)
        report = clips.report(row)
        for text in ("9888 → 9889", "9552", "9627", "16 ranks", "| Both | 1 |"):
            self.assertIn(text, report)
        self.assertNotIn(clips.CAMPAIGN, report)

    def test_bad_receipt(self):
        row = self.row
        for target, key, bad in (
            (row, "threshold", 9.0),
            (row, "both_clipped", True),
            (row, "left", 9889),
            (row, "timing_sha256", "f" * 64),
            (row, "clip_disagreements", 3),
            (row, "mean_abs_rank_capped_delta", 0.1),
            (row["groups"]["neither"], "count", 3196),
            (row["groups"]["indexed_only"], "capped", 3.0),
            (row["groups"]["control_only"], "control", 9.0),
            (row["groups"]["both"], "capped", 0.01),
            (row["groups"]["both"], "loss", float("nan")),
            (row["groups"]["both"], "raw_id", "unexpected"),
        ):
            with (
                self.subTest(key=key),
                patch.dict(target, {key: bad}),
                self.assertRaises(ValueError),
            ):
                clips.check(row)

    def test_timing_mismatch(self):
        data = self.record
        for target, key, bad in (
            (data, "train_seed", 43),
            (data, "world_size", 8),
            (data, "index_smoke_job", 9367),
            (data["indexed"], "first_index_calls", 18),
            (data["indexed"]["preclip"], "above_threshold", 1),
            (data["control"]["preclip"], "threshold", 9.0),
            (data["indexed"]["preclip"], "mean_capped", 0.9),
            (data["comparison"], "matched_replay_ranks", 15),
            (data["comparison"], "max_loss_delta", 0.5),
        ):
            with (
                self.subTest(key=key),
                patch.dict(target, {key: bad}),
                self.assertRaises(ValueError),
            ):
                clips.check(self.row | dict(timing_sha256=clips.digest(data)))

    def test_last_rank(self):
        batch = self.runs[1][1]
        for bad in (batch[400][:-1], batch[400] + batch[400][:1]):
            with patch.dict(batch, {400: bad}), self.assertRaises(ValueError):
                clips._summarize(self.record, self.runs)
        for norm in (True, -1, 35.01, float("nan")):
            with (
                patch.dict(batch[400][-1], grad_norm=norm),
                self.assertRaises(ValueError),
            ):
                clips._summarize(self.record, self.runs)
        with patch.object(tails, "THRESHOLD", 11.0), self.assertRaises(ValueError):
            clips._summarize(self.record, self.runs)


class Campaign(unittest.TestCase):
    def test_staged(self):
        stage = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        root, plan, arms = fixtures.paired(stage, name=clips.CAMPAIGN, jobs=clips.JOBS)

        def run(code, *args):
            return subprocess.run(
                [sys.executable, "-BS", "-", *args],
                input=code,
                cwd=root,
                env=dict(PYTHONPATH="candidate/src"),
                capture_output=True,
                text=True,
            )

        reader = root / "candidate/src/scripts/openbind/profiling/index16_pair.py"
        timing = run(reader.read_text(), *map(str, clips.JOBS))
        self.assertEqual(timing.returncode, 0, timing.stderr)
        report = json.loads(timing.stdout)
        with (
            patch.object(clips.quality, "snapshot", return_value=plan),
            patch.object(clips.card, "read", return_value=report),
            patch.object(clips, "TOKENS", report["control"]["timed_valid_tokens"]),
        ):
            source = clips.emit()
            result = run(source)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn(str(stage), result.stdout)
            self.assertNotIn(clips.CAMPAIGN, result.stdout)
            self.assertNotIn("example", result.stdout)
            row = clips.check(json.loads(result.stdout))
            self.assertEqual(row["clip_disagreements"], 0)
            self.assertEqual(row["mean_abs_rank_preclip_delta"], 0)
            for path, old, new in (
                (root / "plan.json", "stack16-index", "wrong"),
                (reader, "def extract", "def missing"),
                (
                    arms[1][1] / "dispatch.json",
                    '"' + fixtures.rerun.INDEX_CALL + '": 20',
                    '"wrong": 20',
                ),
            ):
                with self.subTest(path=path.name), replaced(path, old, new):
                    result = run(source)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(result.stdout, "")
                    self.assertNotIn(str(stage), result.stderr)
