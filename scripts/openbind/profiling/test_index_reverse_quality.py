"""Offline reversed-index checkpoints, from the dry plan through stub scores."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs
from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import index_reverse_quality as panel
from scripts.openbind.profiling import test_index_batch_quality as rehearsal
from scripts.openbind.profiling.stack_seed_stage import replace_once
from scripts.openbind.profiling.test_graph_depth import replaced, write


def timing():
    row = card.read(card.ROOT / "group-index-batch-768-pair.json")
    row["control"]["job"], row["indexed"]["job"] = panel.JOBS
    return row


class Staging(unittest.TestCase):
    def test_dry(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        report = root / "pair.json"
        write(report, timing())
        out = root / "panel"
        out.mkdir()
        result = subprocess.run(
            [
                sys.executable,
                "-BS",
                "-m",
                panel.__name__,
                str(out),
                panel.CAMPAIGN,
                str(report),
            ],
            cwd=panel.rerun.ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(
            result.stdout, r"^9874/9873, 1 H100, 10 evaluations, runner [a-f0-9]{64}\n$"
        )
        shell = out / panel.SCRIPT
        source = shell.read_text()
        self.assertIn(
            r"candidate candidate-index 9873\nbaseline candidate-control 9874", source
        )
        self.assertIn("pair.extract(root, 9874, 9873)", source)
        for pin in (
            panel.reverse.PLAN,
            panel.reverse.HELPERS,
            panel.reverse.REPORT,
            panel.reverse.trial.ENTRY,
            panel.reverse.trial.live.VERIFIER,
        ):
            self.assertIn(pin, source)
        self.assertNotIn(panel.original.PLAN, source)
        self.assertNotIn(panel.original.timing.HELPERS, source)
        self.assertNotIn(panel.original.timing.REPORT, source)
        batch = shell.with_suffix(".sbatch").read_text()
        for line in (
            "#SBATCH --time=00:39:00",
            "#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1",
            "#SBATCH --nodes=1",
            "#SBATCH --cpus-per-task=8",
            "#SBATCH --mem=96G",
            'PYTHONPATH="$root/baseline/src"',
        ):
            self.assertIn(line, batch)
        self.assertEqual(json.loads((out / "timing.json").read_bytes()), timing())
        with replaced(out / "timing.json", '"smoke_job": 9721', '"smoke_job": 9452'):
            dry = subprocess.run(
                ["bash", shell, "dry", panel.CAMPAIGN, "worker-0"],
                capture_output=True,
            )
            self.assertNotEqual(dry.returncode, 0)

    def test_wrong_campaign_order_or_evidence(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        data = timing()
        with self.assertRaises(ValueError):
            panel.stage(root, "repeat-3hMdWFoA", data)
        for section, change in (
            (data, dict(smoke_job=9452)),
            (data, dict(train_seed=43)),
            (data["control"], dict(job=9873)),
            (data["control"], dict(job=9875)),
            (data["indexed"], dict(job=9873.0)),
            (data["indexed"], dict(first_batch_checks=12)),
            (data["indexed"], dict(first_index_calls=0)),
            (data["control"]["checkpoint"], dict(step=399)),
            (data["comparison"], dict(matched_replay_ranks=7)),
        ):
            with (
                self.subTest(change=change),
                patch.dict(section, change),
                self.assertRaises(ValueError),
            ):
                panel.stage(root, panel.CAMPAIGN, data)
        with patch.object(panel, "TEMPLATE", "0" * 64), self.assertRaises(ValueError):
            panel.stage(root, panel.CAMPAIGN, data)
        self.assertFalse(any(root.iterdir()))


def campaign(stage):
    """Reuse the 9725/26 synthetic inputs and the staged, reversed reader."""

    def build(command, *, cwd):
        executable, flags, mode, code, *args = command
        code = replace_once(
            code,
            "f.smoke(root.parents[1], ref)",
            f"f.JOBS = {panel.JOBS!r}\nf.smoke(root.parents[1], ref)",
        )
        code = replace_once(code, '"".join(ledger)', '"".join(ledger[::-1])')
        return subprocess.check_output([executable, flags, mode, code, *args], cwd=cwd)

    with patch.multiple(
        rehearsal, timing=panel.reverse, subprocess=SimpleNamespace(check_output=build)
    ):
        return rehearsal.campaign(stage)


class Quality(rehearsal.PanelHarness, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(
            patch.multiple(rehearsal, panel=panel, NAME=panel.CAMPAIGN)
        )
        super().setUpClass()

    @classmethod
    def prepare(cls, stage, out):
        with patch.object(rehearsal.scheduler, "panel", panel):
            rehearsal.scheduler.scheduler(stage)
        cls.root, cls.report = campaign(stage)
        out.mkdir()
        return panel.stage(out, panel.CAMPAIGN, cls.report)

    def test_read(self):
        self.assertEqual(self.local("check").returncode, 0)
        result = self.local("read")
        self.assertEqual(result.returncode, 0, result.stderr)
        record = json.loads(result.stdout)
        self.assertEqual(record["train_seed"], 42)
        self.assertEqual(record["reference_job"], 9310)
        self.assertEqual(record["smoke_job"], 9721)
        self.assertEqual(record["checkpoint_step"], 400)
        self.assertEqual(record["evaluations"], 10)
        self.assertEqual(record["quality_job"], int(rehearsal.JOB))
        self.assertEqual(record["seeds"], list(range(5)))
        (pair,) = record["pairs"]
        self.assertEqual((pair["control_job"], pair["indexed_job"]), panel.JOBS)
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertEqual(row["delta"], row["indexed"] - row["control"])
        manifest = json.loads((self.out / "manifest.json").read_bytes())
        self.assertEqual(manifest["training"], [self.report])
        self.assertEqual(manifest["analysis_job"], 9874)
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [f"1 {side} {i}" for i in range(5) for side in ("baseline", "candidate")],
        )

    def test_placement_and_accounting(self):
        before = set(self.root.parent.iterdir())
        for changes in (
            dict(PENDING="worker-2"),
            dict(FAILED="9873"),
            dict(FAILED="9874"),
        ):
            with self.subTest(changes=changes):
                self.assertNotEqual(self.local("submit", **changes).returncode, 0)
        self.assertEqual(before, set(self.root.parent.iterdir()))
        self.assertNotEqual(self.local("read", GPUS="2").returncode, 0)
        self.assertNotEqual(self.local("read", job="9874").returncode, 0)

    def test_changed_ledger_or_checkpoints(self):
        ledger = self.root / "submission/ids"
        correct = ledger.read_text()
        with replaced(
            ledger, correct, "".join(correct.splitlines(keepends=True)[::-1])
        ):
            self.assertNotEqual(self.local("check").returncode, 0)
            self.assertNotEqual(self.local("read").returncode, 0)
        for side, key, job in (
            ("baseline", "candidate-control", "9874"),
            ("candidate", "candidate-index", "9873"),
        ):
            folder = compare_runs.attempt(self.root, side, key)
            run = compare_runs.run_path(folder)
            with (
                self.subTest(job=job),
                replaced(run / "checkpoints/epoch.ckpt", job, "9999"),
            ):
                result = self.local("read")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")

    def test_changed_timing_or_result(self):
        for path, old, new in (
            (self.out / "timing.json", '"smoke_job": 9721', '"smoke_job": 9452'),
            (self.root / "plan.json", panel.reverse.HELPERS, "0" * 64),
            (self.out / "result.json", rehearsal.JOB, "9999"),
        ):
            with self.subTest(path=path), replaced(path, old, new):
                result = self.local("read")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")
