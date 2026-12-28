"""End-to-end offline rehearsal with fake scheduler, runtime and EMA scores."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun, zip_reuse_pair
from scripts.openbind.profiling import zip_reuse_quality as driver
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip16_quality import fixture
from scripts.openbind.profiling.test_zip_reuse_pair import fake_arm

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "zip_reuse_quality.sh"
BATCH = SCRIPT.with_suffix(".sbatch")
FILES = ("zip_reuse_quality.py", "zip_quality.py", "zip_results.py", BATCH.name)
QUALITY = 97003


def campaign(stage, jobs):
    fixture(stage)
    for name in ("srun", "sbatch", "stub.py"):
        path = stage / name
        path.write_text(
            path.read_text()
            .replace("zip16_quality", "zip_reuse_quality")
            .replace("100 + job + seed", "100 + job % 100 + seed")
        )
    parent = stage / "runs/parent-cueq-384-8051"
    parent.mkdir(parents=True)
    write(
        parent / "verified.json", dict(global_step=200, next_epoch=1, sha256="a" * 64)
    )
    root = stage / "profiling/repeat-ABCD1234"
    root.mkdir(parents=True)
    plan = rerun.prepare(
        root,
        "S01",
        rerun.BASE,
        1,
        turbo_runtime=8399,
        zip_wide_12=True,
        zip_suffix_pair=True,
        zip_suffix_receiver=True,
        zip_suffix_gc=True,
        zip_reuse_pair=True,
        suffix_first=jobs[0] > jobs[1],
    )
    plan.update(nodes=1, per_node=8, train_seed=42)
    zip_reuse_pair.adapt(root, plan)
    dry = stage / "dry"
    shutil.copytree(root, dry, copy_function=os.link)
    subprocess.run(
        ["bash", "run_pair.sh", "dry"], cwd=dry, capture_output=True, check=True
    )
    (root / "submission").mkdir()
    arms = {}
    with (root / "submission/ids").open("w") as ids:
        for (side, key, _), job in zip(plan["jobs"], sorted(jobs), strict=True):
            print(side, key, job, file=ids)
            attempt, run, _ = fake_arm(
                root, side, job, compare_runs.attempt(dry, side, key)
            )
            arms[side] = attempt, run
            shutil.copyfile(
                stage / "env/runtime-8399.sha256", run / "runtime-8399.sha256"
            )
            write(run / "summary.json", compare_runs.load_run(run)[0])
            checkpoint = run / "checkpoints/epoch.ckpt"
            checkpoint.parent.mkdir()
            checkpoint.write_text(run.name)
            checkpoint.with_name("last.ckpt").symlink_to(checkpoint.name)
            verification = run / "verified.json"
            write(
                verification,
                driver.panel.graph.read(verification)
                | dict(sha256=rerun.sha(checkpoint)),
            )
    return root, arms


class ReusePanel(unittest.TestCase):
    jobs = (97001, 97002)

    @classmethod
    def setUpClass(cls):
        cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.root, cls.arms = campaign(cls.stage, cls.jobs)
        cls.env = dict(
            PATH=str(cls.stage) + os.pathsep + os.environ["PATH"],
            TEST_PYTHON=sys.executable,
            TEST_JOB=str(QUALITY),
            SBATCH_GPUS="8",
        )
        cls.remote = SCRIPT.read_text().split("<<'REMOTE'\n")[1].split("\nREMOTE\n")[0]
        args = ["bash", SCRIPT, "dry", cls.root.name, "worker-2", *map(str, cls.jobs)]
        cls.digest = subprocess.check_output(args, text=True).split()[-1]
        cls.tar = subprocess.check_output(["tar", "cf", "-", *FILES], cwd=HERE)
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
        if cls.worker(SLURM_GPUS_ON_NODE="2").returncode == 0:
            raise AssertionError("Accepted two GPUs")
        if cls.worker().returncode:
            raise AssertionError([p.read_text() for p in cls.out.glob("failure-*")])

    @classmethod
    def local(cls, action="check", worker="worker-2", jobs=None, **env):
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
                driver.OVERLAY,
                *map(str, jobs or cls.jobs),
            ],
            env=cls.env | env,
            capture_output=True,
            input=cls.tar if action == "submit" else b"",
        )

    @classmethod
    def worker(cls, **env):
        return subprocess.run(
            ["bash", BATCH.name, (cls.out / "argument").read_text().strip()],
            cwd=cls.out,
            env=cls.batch | env,
            capture_output=True,
        )

    def export(self, *, source="baseline", ok=True):
        result = subprocess.run(
            [sys.executable, "-BS", FILES[0], "export"],
            cwd=self.out,
            env=dict(PYTHONPATH=str(self.root / source / "src")),
            capture_output=True,
            text=True,
        )
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr.strip(), "Reuse panel verification failed")

    def test_role_order_and_redirect(self):
        for name in ("runner.sha256", "verified"):
            subprocess.run(
                ["sha256sum", "--quiet", "-c", name], cwd=self.out, check=True
            )
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [f"{s} {n}" for _, s, n in driver.QUEUE],
        )
        text = self.export()
        self.assertEqual(text, (self.out / "result.json").read_text())
        self.export(source="candidate", ok=False)
        for secret in (
            "native",
            "sha256",
            "bounded",
            "decoder",
            self.root.name,
            str(self.stage),
            *driver.panel.quality.PANEL,
        ):
            self.assertNotIn(secret, text)
        result = json.loads(text)
        self.assertEqual({k: result[k] for k in driver.META}, driver.META)
        self.assertEqual(result["quality_job"], QUALITY)
        self.assertEqual(result["seeds"], list(range(5)))
        self.assertEqual(
            (result["checkpoints"], result["evaluations"], result["targets"]),
            (2, 10, 4),
        )
        if self.jobs[1] < self.jobs[0]:
            self.assertIs(result["reuse_first"], True)
        else:
            self.assertNotIn("reuse_first", result)
        (pair,) = result["pairs"]
        self.assertEqual((pair["control_job"], pair["reuse_job"]), self.jobs)
        for metric in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertAlmostEqual(metric["delta"], metric["reuse"] - metric["control"])
            self.assertAlmostEqual(
                metric["delta"], (self.jobs[1] - self.jobs[0]) / 1000
            )
        self.assertFalse((self.root / "quality").exists())
        self.assertNotEqual(self.worker().returncode, 0)

    def test_preflight(self):
        for line in (
            "--gres=gpu:nvidia_h100_80gb_hbm3:1",
            "--time=00:39:00",
            "--no-requeue",
        ):
            self.assertIn("#SBATCH " + line + "\n", BATCH.read_text())
        for args in (
            [self.root.name, "worker-2", "9604", "97002"],
            [self.root.name, "worker-2", "97002", "97002"],
            [self.root.name, "worker-2", "1+97001", "97002"],
            ["../" + self.root.name, "worker-2", "97001", "97002"],
            [self.root.name, "worker-11", "97001", "97002"],
        ):
            self.assertEqual(
                subprocess.run(
                    ["bash", SCRIPT, "dry", *args], capture_output=True
                ).returncode,
                2,
            )
        self.assertEqual(self.local().returncode, 0)
        for bad in (
            dict(FAILED=str(self.jobs[0])),
            dict(FAILED=str(self.jobs[1])),
            dict(worker="worker-4"),
            dict(jobs=self.jobs[::-1]),
        ):
            self.assertNotEqual(self.local(**bad).returncode, 0)

    def test_receipts(self):
        attempt, run = self.arms["candidate"]
        score = driver.panel.folder(self.out, 1, "baseline", 3)
        for path, old, new in (
            (self.out / "config", str(self.jobs[0]), "96000"),
            (run / "checkpoints/epoch.ckpt", str(self.jobs[1]), "96000"),
            # Even byte changes that preserve all totals invalidate the panel.
            (attempt / "rank-0/gc-counts.json", "{", "{ "),
            (score / "scores.json", '"seed": 3', '"seed": 4'),
            (score / "checked.json", str(QUALITY), "97004"),
            (self.out / "zip_quality.py", "Score the six", "Changed the six"),
        ):
            with self.subTest(path=path.name), replaced(path, old, new):
                self.export(ok=False)
        for path, old, new in (
            (attempt / "rank-7/reuse-counts.json", "[400, 1]", "[400, 0]"),
            (attempt / "rank-3/receiver.json", '"prefetch": 12', '"prefetch": 8'),
            (
                self.root / "baseline/src/scripts/openbind/profiling/zip_suffix.py",
                "scheduled eager reuse",
                "changed eager reuse",
            ),
        ):
            with self.subTest(path=path.name), replaced(path, old, new):
                self.assertNotEqual(self.local().returncode, 0)
                self.export(ok=False)


class ReuseFirst(ReusePanel):
    jobs = (97002, 97001)
