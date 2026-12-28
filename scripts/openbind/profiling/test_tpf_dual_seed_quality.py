"""Disconnected timing, checkpoint and reader regressions for seed 43."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import rerun, zip_quality
from scripts.openbind.profiling import test_tpf_dual_seed as timing
from scripts.openbind.profiling import test_tpf_dual_seed_replay as training
from scripts.openbind.profiling import test_tpf_tri_seed_quality as previous
from scripts.openbind.profiling import tpf_dual_seed_quality as panel
from scripts.openbind.profiling.test_graph_depth import replaced

JOB = "9902"


class Quality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse the isolated scheduler and evaluator stubs. Only the two
        # staged readers and their synthetic input receipts differ.
        replay = SimpleNamespace(
            SeedTriangle=training.SeedDual, replay=training.replay, JOBS=training.JOBS
        )
        with patch.multiple(previous, panel=panel, training=replay, JOB=JOB):
            previous.Quality.setUpClass.__func__(cls)

    @classmethod
    def local(cls, action, job=JOB, **env):
        return previous.Quality.local.__func__(cls, action, job, **env)

    def test_read(self):
        self.assertEqual(self.local("check").returncode, 0)
        result = self.local("read")
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data, json.loads((self.out / "result.json").read_bytes()))
        self.assertEqual(
            self.report, json.loads((self.out / "timing.json").read_bytes())
        )
        self.assertEqual(
            (data["train_seed"], data["smoke_job"], data["quality_job"]),
            (43, 9799, int(JOB)),
        )
        self.assertEqual(data["reference_job"], training.JOBS[0])
        self.assertEqual(data["dispatch_reference"], 9310)
        self.assertEqual(data["parent_job"], training.replay.PARENT)
        self.assertTrue(data["background_delivery"])
        self.assertNotIn("receiver_loop", data)
        self.assertEqual(data["seeds"], list(range(5)))
        self.assertEqual(
            (data["checkpoints"], data["evaluations"], data["targets"]), (2, 10, 4)
        )
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [f"1 {side} {i}" for i in range(5) for side in ("baseline", "candidate")],
        )
        (pair,) = data["pairs"]
        self.assertEqual((pair["original_job"], pair["tiles_job"]), training.JOBS)
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertEqual(row["delta"], row["tiles"] - row["original"])
        for private in (
            str(self.stage),
            "sha256",
            "private",
            *zip_quality.quality.PANEL,
        ):
            self.assertNotIn(private, result.stdout.decode())
        (receipts,) = json.loads((self.out / "manifest.json").read_bytes())["pairs"]
        for key in ("prebuild", "build", "timer"):
            self.assertIsNone(receipts["baseline"][key])
            self.assertRegex(receipts["candidate"][key], r"^[0-9a-f]{64}$")

    def test_accounting(self):
        before = set(self.root.parent.iterdir())
        for job in (9799, 9310, training.replay.PARENT, *training.JOBS):
            with self.subTest(job=job):
                self.assertNotEqual(self.local("submit", FAILED=str(job)).returncode, 0)
        self.assertNotEqual(self.local("submit", PENDING="worker-2").returncode, 0)
        self.assertEqual(before, set(self.root.parent.iterdir()))
        self.assertNotEqual(self.local("read", GPUS="2").returncode, 0)
        self.assertNotEqual(self.local("read", job="9903").returncode, 0)

    def test_clean_control(self):
        control, _ = self.arms[0]
        for name in (
            "joint-build.json",
            "joint-seconds.json",
            "tools/prebuild.sh",
            "rank-0/joint-counts.json",
        ):
            path = control / name
            with self.subTest(name=name):
                path.symlink_to("missing")
                try:
                    self.assertNotEqual(self.local("check").returncode, 0)
                finally:
                    path.unlink()

    def test_tamper(self):
        trial, run = self.arms[1]
        control, _ = self.arms[0]
        score = zip_quality.folder(self.out, 1, "candidate", 4)
        timer = trial / "joint-seconds.json"
        for path, before, after in (
            (self.root / "plan.json", '"train_seed": 43', '"train_seed": 42'),
            (self.smoke / "prefix.json", '"matched": 40', '"matched": 39'),
            (control / "tools/tpf_attn_timing.py", "import ", "# drift\nimport "),
            (
                trial / "rank-7/joint-counts.json",
                '"attention_joint_backward": 104',
                '"attention_joint_backward": 103',
            ),
            (
                trial / "rank-3/joint-counts.json",
                '"multiplication_backward": 104',
                '"multiplication_backward": 103',
            ),
            (control / "rank-6/receiver.json", '"ordinal": 200', '"ordinal": 199'),
            (timer, timer.read_text(), "539.25"),
            (trial / "joint-build.json", '"pinned": 1', '"pinned": 0'),
            (run / "replay/epoch-00002/rank-00007.pt", "state-7", "changed"),
            (run / "checkpoints/epoch.ckpt", str(training.JOBS[1]), "1234"),
            (self.out / "timing.json", '"smoke_job": 9799', '"smoke_job": 9712'),
            (self.out / "result.json", JOB, "9903"),
            (score / "scores.json", '"seed": 4', '"seed": 3'),
        ):
            with self.subTest(path=path), replaced(path, before, after):
                result = self.local("read")
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)


class Build(unittest.TestCase):
    def test_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            plan = panel.training.build(root)
            self.assertEqual(plan["parent_job"], 9662)
            self.assertEqual(rerun.sha(root / "plan.json"), panel.training.PLAN)
            self.assertEqual(
                panel.training.quality.snapshot(root), panel.training.SNAPSHOT
            )

    def test_qualification(self):
        report = timing.fixture()
        self.assertEqual(panel.qualification(report), training.JOBS)
        with self.assertRaises(ValueError):
            panel.qualification({"tiles": report["tiles"]})
        for item, bad in (
            (report, dict(train_seed=42)),
            (report, dict(smoke_job=9712)),
            (report, dict(reference_job=9310)),
            (report, dict(parent_job=8051)),
            (report["original"], dict(job=9835)),
            (report["original"], dict(job=float(training.JOBS[0]))),
            (report["tiles"], dict(job=training.JOBS[0])),
            (report["tiles"], dict(job=10**9)),
            (report["tiles"], dict(first_clip_calls=1)),
            (report["original"]["coverage"], dict(custom_hooks=1)),
            (report["tiles"]["coverage"], dict(attention_joint_backward=166399)),
            (report["tiles"]["coverage"], dict(multiplication_joint_forward=596543)),
            (report["comparison"], dict(matched_replay_ranks=7)),
        ):
            with (
                self.subTest(bad=bad),
                patch.dict(item, bad),
                self.assertRaises(ValueError),
            ):
                panel.qualification(report)

    def test_cli(self):
        report = timing.fixture()
        report["reference_job"] = report["original"]["job"] = 10011
        report["tiles"]["job"] = 10015
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            payload = root / "timing.json"
            payload.write_text(json.dumps(report))
            folder = root / "package"
            folder.mkdir()
            campaign = "repeat-fused123"
            out = subprocess.check_output(
                [
                    sys.executable,
                    "-BS",
                    "-m",
                    panel.__name__,
                    folder,
                    campaign,
                    payload,
                ],
                cwd=rerun.ROOT,
                text=True,
            )
            self.assertIn("10011/10015, 1 H100, 10 evaluations", out)
            script = (folder / panel.SCRIPT).read_text()
            self.assertIn(panel.training.PLAN, script)
            self.assertIn(panel.SMOKE, script)
            self.assertIn(campaign, script)
            self.assertIn(
                panel.training.SNAPSHOT,
                (folder / panel.SCRIPT.with_suffix(".py")).read_text(),
            )
            (folder / "timing.json").write_text("{}")
            dry = subprocess.run(
                ["bash", folder / panel.SCRIPT, "dry", campaign, "worker-0"],
                capture_output=True,
            )
            self.assertNotEqual(dry.returncode, 0)
            self.assertFalse(dry.stdout)
