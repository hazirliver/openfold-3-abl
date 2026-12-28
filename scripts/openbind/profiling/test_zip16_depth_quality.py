"""Exercise the ordered depth panel end-to-end with CPU-only receipts."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun, zip16_receive
from scripts.openbind.profiling import test_zip16_depth as training
from scripts.openbind.profiling import zip16_depth_quality as driver
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip16_quality import fixture

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "zip16_depth_quality.sh"
BATCH = SCRIPT.with_suffix(".sbatch")
JOBS = tuple(map(str, training.JOBS))
QUALITY = 90003


def campaign(stage):
    # Reuse the original panel harness. Its mocked srun substitutes only the
    # four-target GPU evaluator and fixture data hash. No scheduler is used.
    fixture(stage)
    for name in ("srun", "sbatch", "stub.py"):
        path = stage / name
        path.write_text(
            path.read_text().replace("zip16_quality", "zip16_depth_quality")
        )
    runtime = (stage / "env/runtime-8399.sha256").read_bytes()
    parent = stage / "runs/parent-native-384-8433"
    parent.mkdir(parents=True)
    (parent / "runtime-8399.sha256").write_bytes(runtime)
    write(
        parent / "verified.json", dict(global_step=200, next_epoch=1, sha256="a" * 64)
    )
    profiles = stage / "profiling"
    profiles.mkdir()
    training._decoder_reference(profiles / zip16_receive.REFERENCE)
    training._receive_reference(profiles / training.depth.REFERENCE)
    root = profiles / "repeat-ABCDEF12"
    _, runs = training._pair(root)
    for run in profiles.glob("*/[bc]*/runs/compare-cueq-384-*"):
        if run.is_dir():
            (run / "runtime-8399.sha256").write_bytes(runtime)
            write(run / "summary.json", compare_runs.load_run(run)[0])
    for _, run in runs:
        path = run / "checkpoints/last.ckpt"
        path.parent.mkdir()
        path.write_text(run.name)
        proof = run / "verified.json"
        write(proof, training.depth.read(proof) | dict(sha256=rerun.sha(path)))
    return root, runs


class DepthPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.root, cls.runs = campaign(cls.stage)
        cls.env = os.environ | dict(
            PATH=str(cls.stage) + os.pathsep + os.environ["PATH"],
            TEST_PYTHON=sys.executable,
            TEST_JOB=str(QUALITY),
            SBATCH_GPUS="8",
        )
        cls.remote = SCRIPT.read_text().split("<<'REMOTE'\n")[1].split("\nREMOTE\n")[0]
        cli = ["bash", SCRIPT, "dry", cls.root.name, "worker-2", *JOBS]
        dry = subprocess.check_output(cli).decode()
        cls.digest = dry.split()[-1]
        cls.tar = subprocess.check_output(
            [
                "tar",
                "cf",
                "-",
                "zip16_depth_quality.py",
                "zip_quality.py",
                "zip_results.py",
                BATCH.name,
            ],
            cwd=HERE,
        )
        submit = cls.local("submit")
        if submit.returncode:
            raise AssertionError(submit.stderr)
        name, job = submit.stdout.decode().splitlines()
        cls.out = cls.root.parent / name
        cls.batch = cls.env | dict(
            STAGE=str(cls.stage),
            SLURM_SUBMIT_DIR=str(cls.out),
            SLURM_JOB_ID=job,
            SLURM_NTASKS="1",
            SLURM_JOB_NUM_NODES="1",
            SLURM_GPUS_ON_NODE="1",
            SLURM_CPUS_PER_TASK="8",
            RUNTIME="8399",
        )
        result = cls.worker()
        if result.returncode:
            raise AssertionError([p.read_text() for p in cls.out.glob("failure-*")])

    @classmethod
    def local(cls, action="check", worker="worker-2", jobs=JOBS, **env):
        return subprocess.run(
            [
                "bash",
                "-c",
                cls.remote,
                "bash",
                cls.stage,
                cls.root.name,
                worker,
                action,
                cls.digest,
                driver.READER,
                *jobs,
            ],
            env=cls.env | env,
            capture_output=True,
            input=cls.tar if action == "submit" else b"",
        )

    @classmethod
    def worker(cls):
        return subprocess.run(
            ["bash", BATCH.name, (cls.out / "argument").read_text().strip()],
            cwd=cls.out,
            env=cls.batch,
            capture_output=True,
        )

    def export(self, ok=True):
        result = subprocess.run(
            [sys.executable, "-BS", "zip16_depth_quality.py", "export"],
            cwd=self.out,
            env=dict(self.env, PYTHONPATH=str(self.root / "candidate/src")),
            capture_output=True,
            text=True,
        )
        if not ok:
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertEqual(result.stderr.strip(), "Depth panel verification failed")
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout

    def test_order_and_export(self):
        for name in ("runner.sha256", "verified"):
            subprocess.run(
                ["sha256sum", "--quiet", "-c", name], cwd=self.out, check=True
            )
        text = (self.out / "result.json").read_text()
        self.assertEqual(text, self.export())
        for secret in (
            "native",
            "sha256",
            self.root.name,
            str(self.stage),
            *driver.panel.quality.PANEL,
        ):
            self.assertNotIn(secret, text)
        row = json.loads(text)
        self.assertEqual({k: row[k] for k in driver.META}, driver.META)
        self.assertEqual(row["quality_job"], QUALITY)
        self.assertEqual(
            (row["checkpoints"], row["evaluations"], row["targets"]), (2, 10, 4)
        )
        self.assertEqual(row["seeds"], list(range(5)))
        (pair,) = row["pairs"]
        self.assertEqual((pair["depth16_job"], pair["depth12_job"]), training.JOBS)
        for metric in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertAlmostEqual(
                metric["delta"], metric["depth16"] - metric["depth12"]
            )
            self.assertAlmostEqual(metric["delta"], -0.001)
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [f"{side} {seed}" for _, side, seed in driver.QUEUE],
        )
        self.assertFalse((self.root / "quality").exists())
        self.assertNotEqual(self.worker().returncode, 0)

    def test_preflight(self):
        for line in (
            "--gres=gpu:nvidia_h100_80gb_hbm3:1",
            "--time=00:39:00",
            "--no-requeue",
        ):
            self.assertIn(f"#SBATCH {line}\n", BATCH.read_text())
        for args in (
            [self.root.name, "worker-2", *JOBS[::-1]],
            [self.root.name, "worker-2", "9548", JOBS[1]],
            [self.root.name, "worker-2", JOBS[0], JOBS[0]],
            [self.root.name, "worker-2", "1+9500", JOBS[1]],
            ["../" + self.root.name, "worker-2", *JOBS],
            [self.root.name, "worker-2,worker-3", *JOBS],
        ):
            self.assertEqual(
                subprocess.run(
                    ["bash", SCRIPT, "dry", *args], capture_output=True
                ).returncode,
                2,
            )
        self.assertEqual(self.local().returncode, 0)
        for bad in (
            dict(FAILED=JOBS[0]),
            dict(FAILED=JOBS[1]),
            dict(worker="worker-4"),
            dict(jobs=JOBS[::-1]),
        ):
            self.assertNotEqual(self.local(**bad).returncode, 0)
        with replaced(
            self.root.parent / training.depth.REFERENCE / "submission/ids",
            "9516",
            "9517",
        ):
            self.assertNotEqual(self.local().returncode, 0)
            self.export(False)

    def test_bound_endpoints_and_scores(self):
        attempt, run = self.runs[0]
        score = driver.panel.folder(self.out, 1, "baseline", 3)
        for path, a, b in (
            (self.out / "config", JOBS[0], "90000"),
            (run / "checkpoints/last.ckpt", JOBS[0], "90000"),
            (attempt / "rank-15/depth.json", '"depth": 16', '"depth": 12'),
            (score / "scores.json", '"seed": 3', '"seed": 4'),
            (score / "checked.json", str(QUALITY), "90004"),
            (self.out / "zip_quality.py", "Score the six", "Changed the six"),
        ):
            with self.subTest(name=path.name), replaced(path, a, b):
                self.export(False)
        with replaced(
            self.root / "candidate/src/scripts/openbind/profiling/zip16_depth.py",
            "CPU_JOB = 9548",
            "CPU_JOB = 9549",
        ):
            self.assertNotEqual(self.local().returncode, 0)
            self.export(False)
