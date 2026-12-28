"""Local seed-43 replay, matched checkpoint, Slurm and quality regressions."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import rerun, zip_quality
from scripts.openbind.profiling import test_tpf_slot_share_quality as slots
from scripts.openbind.profiling import test_tpf_tri_seed as timing
from scripts.openbind.profiling import test_tpf_tri_seed_replay as training
from scripts.openbind.profiling import tpf_tri_seed_quality as panel
from scripts.openbind.profiling.test_graph_depth import replaced, write

JOB = "9802"


def setup(cls):
    """Use the actual replay reader and replace only the synthetic trust anchors."""

    class Fixture(training.SeedTriangle):
        pass

    tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
    with patch.object(slots.panel, "NEW", panel.NEW):
        slots.scheduler(tmp)
    cls.addClassCleanup(Fixture.doClassCleanups)
    runtime = rerun.sha(tmp / "env/runtime-8399.tar")
    with patch.object(training.replay.audit, "RUNTIME", runtime):
        Fixture.setUpClass()
    stage = cls.stage = Fixture.stage
    for name in (
        "sbatch",
        "sacct",
        "srun",
        "sinfo",
        "scontrol",
        "squeue",
        "stub.py",
        "pilot.env",
        "env/runtime-8399.tar",
    ):
        shutil.copy(tmp / name, stage / name)
    root = cls.root = Fixture.root
    cls.arms = Fixture.arms
    cls.smoke = Fixture.smoke
    for _, run in cls.arms:
        ckpt = run / "checkpoints/epoch.ckpt"
        ckpt.parent.mkdir()
        ckpt.write_text(run.name)
        ckpt.with_name("last.ckpt").symlink_to(ckpt.name)
        receipt = run / "verified.json"
        write(receipt, json.loads(receipt.read_bytes()) | dict(sha256=rerun.sha(ckpt)))

    # The synthetic parent, CPU draws and stub evaluation runtime have private
    # hashes. Keep the original checks and recalculate both manifests.
    plan = json.loads((root / "plan.json").read_bytes())
    for side in ("candidate", "baseline"):
        src = root / side / "src"
        reader = src / panel.TOOLS / panel.training.READER
        pins = Fixture.pins | dict(RUNTIME=runtime)
        reader.write_text(
            reader.read_text()
            + "".join(f"\naudit.{k} = {v!r}" for k, v in pins.items())
            + "\n"
        )
        manifest = src.parent / "preflight/helpers"
        names = [line.split("  ")[1] for line in manifest.read_text().splitlines()]
        rerun.manifest(manifest, {name: rerun.sha(src / name) for name in names})
        plan["manifests"][f"{side}/helpers"] = rerun.sha(manifest)
    write(root / "plan.json", plan)
    cls.report = json.loads(Fixture().extract())
    cls.snapshot = panel.training.quality.snapshot(root)
    folder = stage / "package"
    folder.mkdir()
    with (
        patch.multiple(
            panel.training,
            PARENT=training.replay.PARENT,
            SNAPSHOT=cls.snapshot,
            PLAN=rerun.sha(root / "plan.json"),
        ),
        patch.object(panel, "qualification", return_value=training.JOBS),
    ):
        cls.digest = panel.build(folder, root.name, cls.report).split()[-1]
    cls.script = (
        (folder / panel.SCRIPT)
        .read_text()
        .split("<<'REMOTE'\n")[1]
        .split("\nREMOTE\n")[0]
    )
    cls.archive = subprocess.check_output(
        ["tar", "cf", "-", panel.TOOLS, "timing.json"], cwd=folder
    )


class Quality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup(cls)
        cls.env = dict(
            PATH=f"{cls.stage}:/usr/bin:/bin",
            TEST_PYTHON=sys.executable,
            TEST_JOB=JOB,
            SBATCH_GPUS="8",
            FAILED="",
            GPUS="1",
        )
        submitted = cls.local("submit")
        if submitted.returncode:
            raise AssertionError(submitted.stderr)
        folder, job = submitted.stdout.decode().splitlines()
        cls.out = cls.root.parent / folder
        worker = dict(
            cls.env,
            STAGE=str(cls.stage),
            RUNTIME="8399",
            SLURM_NTASKS="1",
            SLURM_JOB_NUM_NODES="1",
            SLURM_CPUS_PER_TASK="8",
            SLURM_JOB_ID=job,
            SLURM_SUBMIT_DIR=str(cls.out),
        )
        result = subprocess.run(
            [
                "bash",
                panel.SCRIPT.with_suffix(".sbatch"),
                (cls.out / "argument").read_text().strip(),
            ],
            cwd=cls.out,
            env=worker,
        )
        if result.returncode:
            raise AssertionError([p.read_text() for p in cls.out.glob("failure-*")])

    @classmethod
    def local(cls, action, job=JOB, **env):
        return subprocess.run(
            [
                "bash",
                "-c",
                cls.script,
                "bash",
                cls.stage,
                cls.root.name,
                cls.out.name if action == "read" else "worker-2",
                action,
                cls.digest,
                job,
                cls.snapshot,
            ],
            input=cls.archive if action == "submit" else b"",
            env=cls.env | env,
            capture_output=True,
        )

    def test_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = panel.training.build(root)
            self.assertEqual(plan["parent_job"], 9662)
            self.assertEqual(rerun.sha(root / "plan.json"), panel.training.PLAN)
            self.assertEqual(
                panel.training.quality.snapshot(root), panel.training.SNAPSHOT
            )
        script = (self.out / panel.SCRIPT.with_suffix(".sbatch")).read_text()
        self.assertIn("#SBATCH --time=00:39:00", script)
        self.assertIn("#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1", script)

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
            (43, 9712, int(JOB)),
        )
        self.assertEqual(data["parent_job"], training.replay.PARENT)
        self.assertEqual(data["reference_job"], training.JOBS[0])
        self.assertEqual(data["dispatch_reference"], 9310)
        self.assertTrue(data["background_delivery"])
        for name in ("receiver_loop", "original_mode", "fused_mode"):
            self.assertNotIn(name, data)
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

    def test_refuse(self):
        before = set(self.root.parent.iterdir())
        for env in (
            dict(FAILED="9712"),
            dict(FAILED=str(training.replay.PARENT)),
            dict(FAILED=str(training.JOBS[1])),
            dict(PENDING="worker-2"),
        ):
            self.assertNotEqual(self.local("submit", **env).returncode, 0)
        self.assertEqual(before, set(self.root.parent.iterdir()))
        self.assertNotEqual(self.local("read", GPUS="2").returncode, 0)
        self.assertNotEqual(self.local("read", job="9803").returncode, 0)

    def test_tamper(self):
        attempt, run = self.arms[1]
        score = zip_quality.folder(self.out, 1, "candidate", 4)
        for path, before, after in (
            (self.root / "plan.json", '"train_seed": 43', '"train_seed": 42'),
            (self.smoke / "prefix.json", '"matched": 40', '"matched": 39'),
            (
                attempt / "rank-7/joint-counts.json",
                '"backward": 104',
                '"backward": 103',
            ),
            (attempt / "rank-6/receiver.json", '"ordinal": 200', '"ordinal": 199'),
            (attempt / "joint-build.json", '"pinned": 1', '"pinned": 0'),
            (run / "replay/epoch-00002/rank-00007.pt", "state-7", "changed"),
            (run / "checkpoints/epoch.ckpt", str(training.JOBS[1]), "1234"),
            (self.out / "timing.json", '"smoke_job": 9712', '"smoke_job": 9513'),
            (self.out / "result.json", JOB, "9803"),
            (score / "scores.json", '"seed": 4', '"seed": 3'),
        ):
            with self.subTest(path=path), replaced(path, before, after):
                result = self.local("read")
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)


class Build(unittest.TestCase):
    def test_reject_timing_drift(self):
        report = timing.fixture()
        self.assertEqual(panel.qualification(report), (9729, 9730))
        for item, bad in (
            (report, dict(train_seed=42)),
            (report, dict(smoke_job=9608)),
            (report, dict(parent_job=8051)),
            (report, dict(receiver_loop=True)),
            (report["tiles"], dict(first_clip_calls=1)),
            (report["tiles"], dict(timed_valid_tokens=810930)),
            (report["tiles"]["coverage"], dict(joint_forward=571584)),
            (report["comparison"], dict(matched_replay_ranks=7)),
        ):
            with (
                self.subTest(bad=bad),
                patch.dict(item, bad),
                self.assertRaises(ValueError),
            ):
                panel.qualification(report)
        report["tiles"]["job"] = 9731
        with self.assertRaises(ValueError):
            panel.qualification(report)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            payload = root / "timing.json"
            payload.write_text(json.dumps(timing.fixture()))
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
            self.assertIn("9729/9730, 1 H100, 10 evaluations", out)
            self.assertIn(panel.training.PLAN, (folder / panel.SCRIPT).read_text())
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
