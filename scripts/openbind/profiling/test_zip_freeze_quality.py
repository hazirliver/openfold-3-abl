"""Offline rehearsal of both submission orders of the freeze quality panel."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import rerun, zip_freeze_pair, zip_freeze_rank
from scripts.openbind.profiling import zip_freeze_quality as driver
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip_freeze_rank import example
from scripts.openbind.profiling.test_zip_gc_quality import campaign

HERE = Path(__file__).parent
SCRIPT = HERE / "zip_freeze_quality.sh"
BATCH = SCRIPT.with_suffix(".sbatch")
FILES = (
    "zip_freeze_quality.py",
    "zip_gc_quality.py",
    "zip_receive_quality.py",
    "zip_quality.py",
    "zip_results.py",
    BATCH.name,
)


def fixture(stage, name, jobs):
    prepare = rerun.prepare

    def adapt(root, *args, **kwargs):
        plan = prepare(root, *args, **kwargs)
        plan.update(nodes=1, per_node=8, train_seed=42)
        return zip_freeze_pair.adapt(root, plan)

    with patch.object(rerun, "prepare", adapt):
        root, attempts = campaign(stage, name, jobs, True)
    for name in ("sbatch", "srun", "stub.py"):
        path = stage / name
        path.write_text(
            path.read_text().replace("zip_gc_quality", "zip_freeze_quality")
        )
    for i, attempt in enumerate(attempts):
        for rank in range(8):
            folder = attempt / f"rank-{rank}"
            data = example(rank, bool(i))
            write(
                folder / "gc-counts.json", zip_freeze_rank.validate(data, rank, bool(i))
            )
            write(folder / "freeze-counts.json", data)
    return root, attempts


class FreezeQuality(unittest.TestCase):
    name = "repeat-GiGVCReJ"
    jobs = (9609, 9610)
    quality_job = 9620

    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        cls.root, cls.attempts = fixture(stage, cls.name, cls.jobs)
        # Exercise the existing private shell and scoring path with local
        # stand-ins for accounting, scheduler, Python runtime and evaluator.
        cls.env = dict(
            PATH=str(stage) + os.pathsep + os.environ["PATH"],
            TEST_PYTHON=sys.executable,
            TEST_JOB=str(cls.quality_job),
            SBATCH_GPUS="8",
        )
        cls.command = ["bash", SCRIPT, "dry", cls.name, "worker-2"]
        dry = subprocess.check_output(cls.command, text=True)
        if not dry.startswith(f"{min(cls.jobs)}/{max(cls.jobs)},"):
            raise AssertionError("Wrong launch order")
        cls.digest = dry.split()[-1]
        cls.script = SCRIPT.read_text().split("<<'REMOTE'\n")[1].split("\nREMOTE\n")[0]
        cls.tar = subprocess.check_output(["tar", "cf", "-", *FILES], cwd=HERE)
        submitted = cls.local("submit")
        if submitted.returncode:
            raise AssertionError(submitted.stderr)
        folder, job = submitted.stdout.decode().splitlines()
        cls.out = cls.root.parent / folder
        cls.batch = cls.env | dict(
            STAGE=str(stage),
            SLURM_SUBMIT_DIR=str(cls.out),
            SLURM_JOB_ID=job,
            SLURM_NTASKS="1",
            SLURM_JOB_NUM_NODES="1",
            SLURM_CPUS_PER_TASK="8",
            RUNTIME="8399",
        )
        cls.argument = (cls.out / "argument").read_text().strip()
        if cls.worker(SLURM_GPUS_ON_NODE="2").returncode == 0:
            raise AssertionError("Accepted multiple GPUs")
        result = cls.worker()
        if result.returncode:
            raise AssertionError([p.read_text() for p in cls.out.glob("failure-*")])

    @classmethod
    def local(cls, action, worker="worker-2", **env):
        return subprocess.run(
            [
                "bash",
                "-c",
                cls.script,
                "bash",
                cls.stage,
                cls.root.name,
                worker,
                action,
                cls.digest,
            ],
            env=cls.env | env,
            capture_output=True,
            input=cls.tar if action == "submit" else b"",
        )

    @classmethod
    def worker(cls, **env):
        return subprocess.run(
            ["bash", BATCH.name, cls.argument],
            cwd=cls.out,
            env=cls.batch | env,
            capture_output=True,
        )

    def export(self):
        return subprocess.run(
            [sys.executable, "-BS", FILES[0], "export"],
            cwd=self.out,
            env=dict(PYTHONPATH=str(self.root / "candidate/src")),
            capture_output=True,
            text=True,
        )

    def test_receipt_and_roles(self):
        self.assertTrue((self.out / "verified").is_file())
        self.assertFalse((self.root / "quality").exists())
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [f"{s} {i}" for i in range(5) for s in ("baseline", "candidate")],
        )
        text = (self.out / "result.json").read_text()
        for private in (
            "sha256",
            str(self.stage),
            self.root.name,
            "bounded",
            "native",
            "decoder",
            "gc_boundaries",
            *driver.panel.quality.PANEL,
        ):
            self.assertNotIn(private, text)
        result = json.loads(text)
        self.assertEqual(
            result,
            {
                "crop": 384,
                "depth": 12,
                "world_size": 8,
                "cpu_job": 9330,
                "quality_job": self.quality_job,
                "train_seed": 42,
                "checkpoint_step": 400,
                "checkpoints": 2,
                "evaluations": 10,
                "targets": 4,
                "rollouts": 5,
                "seeds": list(range(5)),
                "pairs": result["pairs"],
                "background_delivery": True,
                "gc_schedule": True,
                "gc_clean": True,
                "gc_freeze_384": True,
            },
        )
        (pair,) = result["pairs"]
        self.assertEqual((pair["control_job"], pair["scheduled_job"]), self.jobs)
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["analysis_job"], max(self.jobs))
        self.assertEqual([p["seed"] for p in pair["per_seed"]], list(range(5)))
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertAlmostEqual(row["delta"], (self.jobs[1] - self.jobs[0]) / 1000)
            self.assertAlmostEqual(row["scheduled"] - row["control"], row["delta"])
        self.assertEqual(self.export().stdout.strip(), text.strip())
        self.assertNotEqual(self.worker().returncode, 0)

    def test_launch_pins(self):
        for flag in (
            "--time=00:39:00",
            "--no-requeue",
            "--gres=gpu:nvidia_h100_80gb_hbm3:1",
        ):
            self.assertIn("#SBATCH " + flag + "\n", BATCH.read_text())
        pins = self.out / "runner.sha256"
        self.assertEqual(self.argument, rerun.sha(pins))
        paths = [self.out / name for name in (*FILES, "config")]
        paths.extend([self.root / "plan.json", self.root / "submission/ids"])
        for job, attempt in zip(self.jobs, self.attempts, strict=True):
            paths.append(
                self.root / f"candidate/runs/compare-cueq-384-{job}/verified.json"
            )
            paths.extend(
                attempt / f"rank-{i}" / name
                for i in range(8)
                for name in ("gc-counts.json", "freeze-counts.json")
            )
        self.assertEqual(
            pins.read_text().splitlines(),
            [f"{rerun.sha(p)}  {p.name if p.parent == self.out else p}" for p in paths],
        )
        self.assertEqual((self.out / "config").read_text().strip(), self.name)
        self.assertEqual(len(self.digest), 64)
        for cmd in (
            self.command + ["--clean"],
            self.command[:-2] + ["repeat-ZwMqyEmt", "worker-2"],
        ):
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)

    def test_preflight(self):
        before = set(self.root.parent.iterdir())
        self.assertEqual(self.local("check").returncode, 0)
        for job in self.jobs:
            self.assertNotEqual(self.local("submit", FAILED=str(job)).returncode, 0)
        self.assertNotEqual(self.local("submit", worker="worker-3").returncode, 0)
        tools = self.root / "candidate/src/scripts/openbind/profiling"
        a, b = self.attempts
        ledger = self.root / "submission/ids"
        order = ledger.read_text()
        for path, old, new in (
            (ledger, f"clean-1 {self.jobs[0]}", f"clean-1 {self.jobs[1]}"),
            (ledger, order, "".join(reversed(order.splitlines(keepends=True)))),
            (self.root / "plan.json", "gc_freeze_384", "wrong"),
            (tools / "zip_receive.py", "import json", "wrong"),
            (tools / "zip_freeze_pair.py", "import json", "wrong"),
            (tools / "zip_freeze_rank.py", "import gc", "wrong"),
            (tools / "quality.py", "import os", "wrong"),
            (a / "rank-0/gc-counts.json", '"scheduled": true', '"scheduled": false'),
            (b / "rank-7/freeze-counts.json", '"freeze": true', '"freeze": false'),
        ):
            with self.subTest(path=path.name), replaced(path, old, new):
                self.assertNotEqual(self.local("check").returncode, 0)
        self.assertEqual(set(self.root.parent.iterdir()), before)

    def test_changed_archives_fail_export(self):
        slot = driver.panel.folder(self.out, 1, "candidate", 4)
        control, frozen = self.jobs
        (other,) = set(driver.PANELS) - {self.name}
        for path, old, new in (
            (self.out / "config", self.name, other),
            (
                self.out / "manifest.json",
                '"gc_freeze_384": true',
                '"gc_freeze_384": false',
            ),
            (
                self.root
                / f"candidate/runs/compare-cueq-384-{control}/checkpoints/epoch.ckpt",
                str(control),
                str(frozen),
            ),
            (
                self.attempts[1] / "rank-3/freeze-counts.json",
                '"transition_ns": 100',
                '"transition_ns": 101',
            ),
            (
                slot / "checked.json",
                f'"quality_job": {self.quality_job}',
                f'"quality_job": {self.quality_job + 1}',
            ),
            (slot / "scores.json", '"seed": 4', '"seed": 3'),
            (self.out / "zip_gc_quality.py", "import os", "import os  "),
        ):
            with self.subTest(path=path.name), replaced(path, old, new):
                result = self.export()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertEqual(
                    result.stderr.strip(), "Freeze panel verification failed"
                )


class FreezeFirst(FreezeQuality):
    name = "repeat-eWy9Ooxl"
    jobs = (9650, 9649)
    quality_job = 9660


if __name__ == "__main__":
    unittest.main()
