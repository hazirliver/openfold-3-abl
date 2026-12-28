"""Offline checks of seed-43 clipping on both sides of the threshold."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import hopper_tails as tails
from scripts.openbind.profiling import index16_pair_clip as original
from scripts.openbind.profiling import index16_seed_clip as clips
from scripts.openbind.profiling import test_index16_seed_pair as staged
from scripts.openbind.profiling.test_graph_depth import replaced
from scripts.openbind.profiling.test_index16_pair_clip import synthetic
from scripts.openbind.profiling.test_index16_seed_check import fixture


class Clip(unittest.TestCase):
    def setUp(self):
        self.record, _ = fixture(clips.JOBS)
        # Reuse the four distinct clipping outcomes with a rank-15 tail.
        data, self.runs = synthetic()
        for role in original.ROLES:
            for key in ("preclip", "mean_preclip_grad_norm", "max_preclip_grad_norm"):
                self.record[role][key] = data[role][key]
        comparison = self.record["comparison"]
        for key in (
            "mean_abs_mean_loss_delta",
            "max_loss_delta",
            "largest_changes",
            "mean_capped_norm_delta",
        ):
            comparison[key] = data["comparison"][key]
        comparison["worst_update"] = tails.compare_samples(
            self.runs[0][1], self.runs[1][1], 16
        )["worst_update"]
        self.row = clips.reader._summarize(self.record, self.runs)
        read = clips.card.read

        def timing(path):
            if path == clips.card.ROOT / (clips.STEM + ".json"):
                return self.record
            return read(path)

        self.enterContext(patch.object(clips.card, "read", timing))

    def cli(self, flag):
        output = io.StringIO()
        with (
            patch.object(sys, "argv", [clips.__name__, flag]),
            patch.object(sys, "stdin", io.StringIO(json.dumps(self.row))),
            redirect_stdout(output),
        ):
            clips.main()
        return output.getvalue()

    def test_emit(self):
        script = self.cli("--emit")
        compile(script, "seed43-clip", "exec")
        for token in (
            clips.CAMPAIGN,
            str(clips.JOBS),
            "5f85f309e2f0d097e67b465c1c3cb33ef09d4239cc37f61a6d5ac89ac2754ba4",
            "28986cd945626ee7dd53163ec6bf8da19be989c38c52ecb52e3417d05f1f868f",
            staged.run.PAIR_OUT,
            staged.run.HELPERS,
            original.digest(self.record),
            "pair.extract(root, *JOBS)",
        ):
            self.assertIn(token, script)
        self.assertNotIn(original.CAMPAIGN, script)
        self.assertEqual(original.JOBS, (9888, 9889))

    def test_roles_and_report(self):
        row = json.loads(self.cli("--check"))
        self.assertEqual((row["left"], row["right"]), (9893, 9892))
        self.assertEqual(row["clip_disagreements"], 2)
        self.assertEqual(row["shared_unclipped"], 3197)
        self.assertEqual(row["both_clipped"], 1)
        self.assertEqual(row["groups"]["indexed_only"]["maximum"], 29)
        self.assertEqual(row["mean_abs_rank_preclip_delta"], 51 / 3200)
        self.assertEqual(row["mean_abs_rank_capped_delta"], 8 / 3200)
        self.assertEqual(row["mean_abs_rank_loss_delta"], 1 / 3200)
        report = self.cli("--report")
        for text in (
            "seed 43",
            "indexed job 9892 first",
            "| Control | 9893",
            "| Both | 1 |",
        ):
            self.assertIn(text, report)
        for text in (clips.CAMPAIGN, "9552", "9627", "9888", "9889"):
            self.assertNotIn(text, report)

    def test_invalid_export(self):
        row = self.row
        for obj, change in (
            (row, dict(left=9892, right=9893)),
            (row, dict(timing_sha256="0" * 64)),
            (row, dict(threshold=9.0)),
            (row, dict(both_clipped=True)),
            (row, dict(clip_disagreements=3)),
            (row, dict(mean_abs_rank_capped_delta=1.0)),
            (row["groups"]["control_only"], dict(capped=4.0)),
            (row["groups"]["both"], dict(loss=float("nan"))),
            (row["groups"]["neither"], dict(extra="private")),
        ):
            with (
                self.subTest(fields=list(change)),
                patch.dict(obj, change),
                self.assertRaises(ValueError),
            ):
                clips.check(row)

    def test_changed_timing(self):
        for obj, change in (
            (self.record, dict(train_seed=42)),
            (self.record, dict(index_smoke_job=9887)),
            (self.record["indexed"], dict(first_batch_checks=2)),
            (self.record["comparison"], dict(matched_replay_ranks=15)),
            (self.record["control"]["preclip"], dict(above_threshold=1)),
            (self.record["comparison"], dict(mean_abs_mean_loss_delta=0.05)),
        ):
            with (
                self.subTest(fields=list(change)),
                patch.dict(obj, change),
                self.assertRaises(ValueError),
            ):
                clips.check(self.row | dict(timing_sha256=original.digest(self.record)))
        batch = self.runs[1][1]
        with patch.dict(batch, {400: batch[400][:-1]}), self.assertRaises(ValueError):
            clips.reader._summarize(self.record, self.runs)


class Campaign(unittest.TestCase):
    def test_emitted_reader(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        stage = tmp / "sim"
        tools, env, _, control = staged.references(tmp, stage)
        staged.seed.rewrite(tmp / "bin/sbatch", {"9900": "9891"})
        calls = tmp / "calls"
        result = staged.invoke(
            staged.run, tools, dict(env, CALLS=str(calls)), "--submit"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        root = Path(calls.read_text().splitlines()[0].split()[-6]).parents[2]
        with patch.object(staged, "JOBS", clips.JOBS):
            (_, a), (_, b) = staged.complete(root, control)

        def run(script, *args):
            return subprocess.run(
                [sys.executable, "-BS", "-", *args],
                cwd=root,
                env={"PYTHONPATH": "candidate/src"},
                input=script,
                capture_output=True,
                text=True,
            )

        reader = root / "candidate/src/scripts/openbind/profiling/index16_pair.py"
        result = run(reader.read_text(), *map(str, clips.JOBS))
        self.assertEqual(result.returncode, 0, result.stderr)
        timing = json.loads(result.stdout)
        # Synthetic CPU draws and token counts differ from the production fixture.
        pins = dict(
            reader=clips.rerun.sha(reader),
            plan=clips.rerun.sha(root / "plan.json"),
            launcher=clips.rerun.sha(root / "run_pair.sh"),
            helpers=clips.rerun.sha(root / "candidate/preflight/helpers"),
        )
        with (
            patch.object(clips.reader, "CAMPAIGN", root.name),
            patch.object(clips.reader, "timing", return_value=timing),
            patch.object(clips.reader.quality, "snapshot", return_value=None),
            patch.object(clips.reader.quality, "pins", return_value=pins),
        ):
            script = clips.emit()
            result = run(script)
            self.assertEqual(result.returncode, 0, result.stderr)
            row = clips.check(json.loads(result.stdout))
            self.assertEqual(row["clip_disagreements"], 0)
            self.assertEqual(row["mean_abs_rank_preclip_delta"], 0.0)
            for private in (str(stage), root.name, "example"):
                self.assertNotIn(private, result.stdout)
            for path, old, new in (
                (root / "plan.json", "stack16-index", "other"),
                (reader, "def extract", "def missing"),
                (a / "replay/epoch-00002/rank-00015.pt", "replay 15", "other"),
                (
                    b / "dispatch.json",
                    '"_checked_index_batch": 3',
                    '"_checked_index_batch": 2',
                ),
            ):
                with self.subTest(path=path.name), replaced(path, old, new):
                    result = run(script)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(result.stdout, "")
                    self.assertNotIn(str(stage), result.stderr)
