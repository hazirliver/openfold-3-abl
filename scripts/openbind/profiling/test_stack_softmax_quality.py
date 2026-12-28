"""CPU-only checks of both optimizer choices with a private stub scheduler."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import compare_runs
from scripts.openbind.profiling import stack_softmax_prepare as prep
from scripts.openbind.profiling import stack_softmax_quality as driver
from scripts.openbind.profiling import test_stack_adds_quality as original
from scripts.openbind.profiling import test_stack_softmax_prepare as training
from scripts.openbind.profiling.test_graph_depth import replaced
from scripts.openbind.profiling.test_stack_receive_quality import TOOLS, setup

MODULE = "scripts.openbind.profiling.stack_softmax_quality"
SCRIPT = Path(__file__).resolve().with_name("stack_softmax_quality.sh")
BATCH = TOOLS / "stack_softmax_quality.sbatch"
FILES = (TOOLS / "stack_softmax_quality.py", *original.FILES[1:-1], BATCH)


class Routing(unittest.TestCase):
    def test_staged_helper_drift(self):
        for loop in (False, True):
            wrong = prep.pins(loop) | {"stack_adds_pair.py": "0" * 64}
            with (
                patch.object(prep, "pins", return_value=wrong),
                self.assertRaises(ValueError),
            ):
                driver.helper_pins(loop)
            with patch.object(prep, "PROOF", "TBD"), self.assertRaises(ValueError):
                driver.helper_pins(loop)

    def test_distinct_coverage(self):
        for mode in ("ordered", "softmax"):
            proof = training.proof(mode)
            counts = {
                k: n * 1600
                for k, n in proof.items()
                if k not in ("crop", "mode", "version")
            }
            coverage = dict(ranks=8, updates=200, rank_updates=1600, **counts)
            arm = dict(
                job=9700,
                coverage=coverage,
                receiver=dict(warmup=dict(deliveries=160), timed=dict(deliveries=1440)),
            )
            driver.verify_arm(arm, mode, 9700, False)
            driver.verify_arm(dict(arm, first_clip_calls=1), mode, 9700, True)
            for other in (
                "original",
                "fused",
                "softmax" if mode == "ordered" else "ordered",
            ):
                with self.assertRaises(ValueError):
                    driver.verify_arm(arm, other, 9700, False)
            for update, loop in (
                (dict(first_clip_calls=1), False),
                (dict(first_clip_calls=True), True),
                (dict(job=9701), False),
                (dict(coverage=dict(coverage, backwards=1)), False),
                (dict(coverage=dict(coverage, strided_launches=0.0)), False),
            ):
                with self.assertRaises(ValueError):
                    driver.verify_arm(arm | update, mode, 9700, loop)

    def test_dry_cli_rejects_unrelated_jobs(self):
        root = "repeat-ABCDEFGH"
        for args in (
            [root, "worker-2", "9608", "9701"],
            [root, "worker-2", "9701", "9701"],
            [root, "worker-2", "9701", "9700"],
            [root, "worker-2", "1+9700", "9701"],
            [root, "worker-2", "9700", "9701", "--other"],
            [root, "worker-11", "9700", "9701"],
            ["../" + root, "worker-2", "9700", "9701"],
        ):
            result = subprocess.run(["bash", SCRIPT, "dry", *args], capture_output=True)
            self.assertEqual((result.returncode, result.stdout), (2, b""))


class SoftmaxPanel(unittest.TestCase):
    loop = False
    jobs = (9700, 9701)

    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        setup(stage)
        for name in ("srun", "sbatch", "stub.py"):
            path = stage / name
            path.write_text(
                path.read_text()
                .replace("stack_receive_quality", "stack_softmax_quality")
                .replace("100 + job + seed", "100 + job % 100 + seed")
            )
        # Rebuild the same 9310 reference and private control/fused runs
        # as the additions fixture, with only the new timing overlay.
        with patch.multiple(original, training=training, adapt=prep.adapt):
            cls.root = original.campaign(stage, "repeat-ABCD1234", cls.jobs, cls.loop)
        cls.env = dict(
            PATH=str(stage) + os.pathsep + os.environ["PATH"],
            TEST_PYTHON=sys.executable,
            TEST_JOB="9710",
            SBATCH_GPUS="8",
        )
        args = ["dry", cls.root.name, "worker-2", *map(str, cls.jobs)]
        if cls.loop:
            args.append("--receiver-loop")
        dry = subprocess.check_output(["bash", SCRIPT, *args], text=True)
        cls.digest = dry.split()[-1]
        cls.pins = driver.helper_pins(cls.loop)
        cls.remote = SCRIPT.read_text().split("<<'REMOTE'\n")[1].split("\nREMOTE\n")[0]
        cls.tar = subprocess.check_output(
            ["tar", "cf", "-", *FILES], cwd=SCRIPT.parents[3]
        )
        result = cls.local("submit")
        if result.returncode:
            raise AssertionError(result.stderr)
        folder, job = result.stdout.decode().splitlines()
        cls.out = cls.root.parent / folder
        cls.batch = cls.env | dict(
            STAGE=str(stage),
            SLURM_SUBMIT_DIR=str(cls.out),
            SLURM_JOB_ID=job,
            SLURM_NTASKS="1",
            SLURM_JOB_NUM_NODES="1",
            SLURM_GPUS_ON_NODE="1",
            SLURM_CPUS_PER_TASK="8",
            RUNTIME="8399",
        )
        if cls.worker(SLURM_GPUS_ON_NODE="2").returncode == 0:
            raise AssertionError("Accepted two GPUs")
        if cls.worker().returncode:
            raise AssertionError([p.read_text() for p in cls.out.glob("failure-*")])

    @classmethod
    def local(cls, action="check", *, loop=None, jobs=None, worker="worker-2", **env):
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
                *map(str, jobs or cls.jobs),
                str(int(cls.loop if loop is None else loop)),
                cls.pins,
            ],
            env=cls.env | env,
            input=cls.tar if action == "submit" else b"",
            capture_output=True,
        )

    @classmethod
    def worker(cls, **env):
        return subprocess.run(
            ["bash", BATCH, (cls.out / "argument").read_text().strip()],
            cwd=cls.out,
            env=cls.batch | env,
            capture_output=True,
        )

    def export(self, source="baseline", ok=True):
        result = subprocess.run(
            [sys.executable, "-BS", "-m", MODULE, "export"],
            cwd=self.out,
            env=dict(PYTHONPATH=str(self.root / source / "src")),
            text=True,
            capture_output=True,
        )
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr.strip(), "Softmax panel verification failed")

    def test_results(self):
        text = self.export()
        self.assertEqual(text, (self.out / "result.json").read_text())
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [f"1 {s} {n}" for _, s, n in driver.QUEUE],
        )
        for value in (
            "native",
            "sha256",
            "bounded",
            "decoder",
            self.root.name,
            str(self.stage),
            *driver.panel.quality.PANEL,
        ):
            self.assertNotIn(value, text)
        result = json.loads(text)
        self.assertIs(result["stack_softmax_pair"], True)
        self.assertEqual(
            (result["original_mode"], result["fused_mode"]), ("ordered", "softmax")
        )
        self.assertIs(result["background_delivery"], True)
        if self.loop:
            self.assertIs(result["receiver_loop"], True)
        else:
            self.assertNotIn("receiver_loop", result)
        self.assertEqual(
            (result["smoke_job"], result["reference_job"], result["quality_job"]),
            (9608, 9310, 9710),
        )
        self.assertEqual(
            (result["checkpoints"], result["evaluations"], result["targets"]),
            (2, 10, 4),
        )
        self.assertEqual(result["seeds"], list(range(5)))
        (pair,) = result["pairs"]
        self.assertEqual((pair["original_job"], pair["fused_job"]), self.jobs)
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertAlmostEqual(row["delta"], 0.001)
            self.assertEqual(row["delta"], row["fused"] - row["original"])
        self.assertFalse((self.root / "quality").exists())
        self.assertNotEqual(self.worker().returncode, 0)

    def test_guards_and_pins(self):
        self.assertEqual(
            json.loads((self.out / "pins.json").read_text()), prep.pins(self.loop)
        )
        self.assertEqual(
            driver.panel.digest(self.out / "pins.json"), driver.PIN_SHA[self.loop]
        )
        for name in ("verified", "runner.sha256"):
            subprocess.run(
                ["sha256sum", "--quiet", "-c", name], cwd=self.out, check=True
            )
        for line in (
            "--gres=gpu:nvidia_h100_80gb_hbm3:1",
            "--time=00:39:00",
            "--no-requeue",
        ):
            self.assertIn("#SBATCH " + line + "\n", (self.out / BATCH).read_text())
        self.assertEqual(self.local().returncode, 0)
        for change in (
            dict(worker="worker-3"),
            dict(loop=not self.loop),
            dict(jobs=self.jobs[::-1]),
            *(dict(FAILED=str(n)) for n in self.jobs),
        ):
            self.assertNotEqual(self.local(**change).returncode, 0)
        self.export("candidate", ok=False)

    def test_receipt_drift(self):
        folder = compare_runs.attempt(self.root, "candidate", driver.pair.KEYS[1])
        run = compare_runs.run_path(folder)
        score = driver.panel.folder(self.out, 1, "candidate", 3)
        paths = [
            (self.out / "pins.json", "stack_adds_pair.py", "stack_adds_pair_old.py"),
            (folder / "rank-7/adds-counts.json", '"backwards": 24', '"backwards": 23'),
            (folder / "rank-6/receiver.json", '"rank": 6', '"rank": 7'),
            (run / "checkpoints/epoch.ckpt", str(self.jobs[1]), "9800"),
            (self.stage / prep.SMOKE / "submission/ids", "9608", "9513"),
            (self.out / "config", str(self.jobs[1]), "9801"),
            (score / "scores.json", '"seed": 3', '"seed": 4'),
            (score / "checked.json", '"quality_job": 9710', '"quality_job": 9711'),
        ]
        if self.loop:
            paths.append((run / "dispatch.json", prep.rerun.CLIP_CALL, "other"))
        for path, before, after in paths:
            with self.subTest(file=path.name), replaced(path, before, after):
                self.export(ok=False)


class BatchedSoftmaxPanel(SoftmaxPanel):
    loop = True
    jobs = (9704, 9705)
