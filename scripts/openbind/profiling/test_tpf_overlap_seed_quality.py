"""Exercise both concurrent seed-43 endpoints with a disconnected evaluator."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import test_tpf_concurrent_prefix as startup
from scripts.openbind.profiling import test_tpf_dual_seed as timing
from scripts.openbind.profiling import test_tpf_dual_seed_replay as replay
from scripts.openbind.profiling import test_tpf_tri_seed_quality as previous
from scripts.openbind.profiling import tpf_overlap_seed_quality as panel
from scripts.openbind.profiling.test_graph_depth import replaced, write

JOBS, JOB = (10071, 10072), 10073


def fixture():
    report = timing.fixture()
    report["reference_job"] = report["original"]["job"] = JOBS[0]
    report["tiles"]["job"] = JOBS[1]
    return report


def _stage(root, parent, digest, prior=panel.training.dual._stage):
    # Rebind just the synthetic audit inputs before applying the startup patch.
    plan = prior(root, parent, digest)
    (pins,) = {
        panel.training._side(root, side, plan) for side in ("baseline", "candidate")
    }
    plan["joint_rank_sha256"], helpers = pins
    for side in ("baseline", "candidate"):
        plan["manifests"][side + "/helpers"] = helpers
    write(root / "plan.json", plan)
    return plan


class Quality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Fixture(replay.SeedDual):
            jobs = JOBS

            @classmethod
            def prepare_files(cls, stage, receipt):
                super().prepare_files(stage, receipt)
                trial = cls.arms[1][0]
                (trial / "joint-seconds.json").unlink()
                with patch.object(startup, "JOB", JOBS[1]):
                    startup.fixture(trial, "concurrent")

        def scheduler(root, setup=previous.slots.scheduler):
            setup(root)
            stub = root / "stub.py"
            stub.write_text(
                panel.replace_once(
                    stub.read_text(),
                    "(100 + job + seed) / 1000",
                    "(800 + job % 100 + seed) / 1000",
                )
            )

        training = SimpleNamespace(
            SeedTriangle=Fixture, replay=replay.replay, JOBS=JOBS
        )
        with (
            patch.multiple(previous, panel=panel, training=training, JOB=str(JOB)),
            patch.object(previous.slots, "scheduler", scheduler),
            patch.object(replay.training, "_stage", _stage),
        ):
            previous.Quality.setUpClass.__func__(cls)

    @classmethod
    def local(cls, action, job=str(JOB), **env):
        return previous.Quality.local.__func__(cls, action, job, **env)

    def test_read(self):
        checked = self.local("check")
        self.assertEqual(checked.returncode, 0, checked.stderr)
        result = self.local("read")
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual((data["reference_job"], data["quality_job"]), (JOBS[0], JOB))
        self.assertEqual(data["parent_job"], replay.replay.PARENT)
        self.assertEqual((data["train_seed"], data["evaluations"]), (43, 10))
        self.assertNotIn(str(self.stage), result.stdout.decode())
        self.assertNotIn("sha256", result.stdout.decode())
        (endpoints,) = json.loads((self.out / "manifest.json").read_bytes())["pairs"]
        self.assertIsNone(endpoints["baseline"]["startup"])
        self.assertNotIn("timer", endpoints["candidate"])
        self.assertEqual(
            endpoints["candidate"]["startup"],
            [panel.audit._digest(self.arms[1][0] / p) for p in panel.CLOCKS],
        )
        for side, (_, run) in zip(("baseline", "candidate"), self.arms, strict=True):
            self.assertEqual(
                endpoints[side]["checkpoint"],
                panel.audit._digest(run / "checkpoints/epoch.ckpt"),
            )

    def test_tamper(self):
        trial = self.arms[1][0]
        for path in (
            *(run / "checkpoints/epoch.ckpt" for _, run in self.arms),
            *(trial / name for name in panel.CLOCKS),
            self.root / "plan.json",
            self.out / "timing.json",
        ):
            # A single trailing byte changes the digest while preserving JSON.
            with (
                self.subTest(path=path),
                replaced(path, path.read_text(), path.read_text() + " "),
            ):
                result = self.local("read")
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)

    def test_invalid_accounting(self):
        for job in (9799, 9310, 9634, 9635, replay.replay.PARENT, *JOBS):
            self.assertNotEqual(self.local("check", FAILED=str(job)).returncode, 0)
        self.assertNotEqual(self.local("read", GPUS="2").returncode, 0)


class Panel(unittest.TestCase):
    def test_inputs(self):
        report = fixture()
        self.assertEqual(panel.qualification(report), JOBS)
        for change in (
            dict(train_seed=42),
            dict(parent_job=8051),
            dict(audit_job=9634),
            dict(reference_job=9310),
            dict(smoke_job=9712),
            dict(tiles=report["tiles"] | dict(timed_valid_tokens=810930)),
            dict(comparison=report["comparison"] | dict(matched_replay_ranks=7)),
        ):
            with self.assertRaises(ValueError):
                panel.qualification(report | change)
        for first in (10059, JOBS[1], JOB):
            report["reference_job"] = report["original"]["job"] = first
            with self.assertRaises(ValueError):
                panel.qualification(report)

    def test_cli(self):
        report = fixture()
        result = card.read(card.ROOT / "tpf-dual-seed43-768-quality.json")
        result.update(quality_job=JOB, reference_job=JOBS[0])
        (row,) = result["pairs"]
        row.update(original_job=JOBS[0], tiles_job=JOBS[1])
        cli = [sys.executable, "-BS", "-m", panel.__name__]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            timing_path = root / "timing.json"
            write(timing_path, report)
            package = root / "package"
            package.mkdir()
            out = subprocess.check_output(
                [*cli, package, "repeat-fused123", timing_path], text=True
            )
            self.assertIn("10071/10072, 1 H100, 10 evaluations", out)
            script = (package / panel.SCRIPT).read_text()
            self.assertIn(panel.training.PLAN, script)
            self.assertIn("== 78 ]]", script)
            self.assertNotIn("joint-seconds.json", script)
            self.assertIn("10059 < original", script)
            driver = (package / panel.SCRIPT.with_suffix(".py")).read_text()
            self.assertIn(panel.training.SNAPSHOT, driver)
            self.assertIn("10059 < jobs[0]", driver)
            self.assertIn(
                "10059 < original",
                (package / panel.SCRIPT.with_suffix(".sbatch")).read_text(),
            )
            data = subprocess.check_output(
                [*cli, "--validate", str(JOB), timing_path],
                input=json.dumps(result).encode(),
            )
            self.assertEqual(json.loads(data), result)
        for change in (
            dict(parent_job=8051),
            dict(reference_job=JOBS[1]),
            dict(train_seed=42),
            dict(audit384_job=9635),
            dict(quality_job=JOBS[1]),
        ):
            with self.assertRaises(ValueError):
                panel.validate(result | change, report, JOB)
        row["selection"]["delta"] *= -1
        with self.assertRaises(ValueError):
            panel.validate(result, report, JOB)


if __name__ == "__main__":
    unittest.main()
