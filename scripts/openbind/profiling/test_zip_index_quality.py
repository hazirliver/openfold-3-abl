"""Exercise the index panel locally with synthetic receipts and Slurm stubs."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import zip_index_quality as driver
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_queue_thread import record
from scripts.openbind.profiling.test_zip16_quality import fixture
from scripts.openbind.profiling.test_zip_index import arm

HERE = Path(__file__).parent
SCRIPT = HERE / "zip_index_quality.sh"
BATCH = SCRIPT.with_suffix(".sbatch")
FILES = ("zip_index_quality.py", "zip_quality.py", "zip_results.py", BATCH.name)


def campaign(stage, i):
    root = stage / f"profiling/repeat-{i:08d}"
    root.mkdir(parents=True)
    plan = rerun.prepare(
        root,
        "S01",
        rerun.BASE,
        1,
        turbo_runtime=8399,
        zip_wide_12=True,
        zip_index_pair=True,
        zip_index_receiver=True,
        index_first=i == 2,
    )
    plan.update(nodes=1, per_node=8, train_seed=42)
    write(root / "plan.json", plan)
    (root / "submission").mkdir()
    ledger = []
    for side, job in zip(driver.SIDES, driver.JOBS[i - 1], strict=True):
        ledger.append(f"{side} clean-1 {job}\n")
        attempt, run, _ = arm(root, side, job, 5)
        for rank in range(8):
            folder = attempt / f"rank-{rank}"
            folder.mkdir()
            row = record(rank, 200)
            row["deliveries"]["prefetch"] = 12
            write(folder / "receiver.json", row)
            write(folder / "resource-check.json", row["resources"])
        (run / "runtime-8399.sha256").write_bytes(
            (stage / "env/runtime-8399.sha256").read_bytes()
        )
        write(run / "summary.json", compare_runs.load_run(run)[0])
        checkpoint = run / "checkpoints/epoch.ckpt"
        checkpoint.parent.mkdir()
        checkpoint.write_text(run.name)
        checkpoint.with_name("last.ckpt").symlink_to(checkpoint.name)
        proof = run / "verified.json"
        write(
            proof, driver.panel.graph.read(proof) | dict(sha256=rerun.sha(checkpoint))
        )
    (root / "submission/ids").write_text("".join(ledger if i == 1 else ledger[::-1]))
    return root


def setup(stage):
    fixture(stage)
    parent = stage / "runs/parent-cueq-384-8051"
    parent.mkdir(parents=True)
    write(
        parent / "verified.json", dict(global_step=200, next_epoch=1, sha256="a" * 64)
    )
    for name in ("sbatch", "stub.py"):
        path = stage / name
        path.write_text(path.read_text().replace("zip16_quality", "zip_index_quality"))
    # Reuse the stub evaluator, with a separate round argument for this queue.
    (stage / "srun").write_text(
        """#!/bin/bash
set -eu
[[ $1 == -N1 && $2 == -n1 && $3 == --mpi=none ]]
[[ $4 == python && $5 == -B && $6 == zip_index_quality.py && $7 == score ]]
echo "$8 $9 ${10}" >> "$STAGE/order"
exec python -B - "$7" "$8" "$9" "${10}" < "$STAGE/stub.py"
"""
    )


class IndexPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        setup(cls.stage)
        cls.first, cls.second = (campaign(cls.stage, i) for i in (1, 2))
        cls.env = dict(
            PATH=str(cls.stage) + os.pathsep + os.environ["PATH"],
            TEST_PYTHON=sys.executable,
            SBATCH_GPUS="8",
        )
        cls.digest = (
            subprocess.check_output(
                ["bash", SCRIPT, "dry", cls.first.name, cls.second.name, "worker-2"]
            )
            .decode()
            .split()[-1]
        )
        cls.script = SCRIPT.read_text().split("<<'REMOTE'\n")[1].split("\nREMOTE\n")[0]
        cls.tar = subprocess.check_output(["tar", "cf", "-", *FILES], cwd=HERE)
        submitted = cls.local("submit")
        if submitted.returncode:
            raise AssertionError(submitted.stderr)
        folder, job = submitted.stdout.decode().splitlines()
        cls.out = cls.first.parent / folder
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
    def local(cls, action, worker="worker-2", **env):
        return subprocess.run(
            [
                "bash",
                "-c",
                cls.script,
                "bash",
                cls.stage,
                cls.first.name,
                cls.second.name,
                worker,
                action,
                cls.digest,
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

    def export(self):
        return subprocess.run(
            [sys.executable, "-B", "-S", "zip_index_quality.py", "export"],
            cwd=self.out,
            env=dict(PYTHONPATH=str(self.second / "baseline/src")),
            capture_output=True,
            text=True,
        )

    def test_role_order_and_aggregate(self):
        self.assertTrue((self.out / "verified").is_file())
        for root in (self.first, self.second):
            self.assertFalse((root / "quality").exists())
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [f"{i} {s} {seed}" for i, s, seed in driver.QUEUE],
        )
        text = (self.out / "result.json").read_text()
        for token in (
            "sha256",
            "native",
            "bounded",
            "decoder",
            self.first.name,
            self.second.name,
            str(self.stage),
            *driver.panel.quality.PANEL,
        ):
            self.assertNotIn(token, text)
        result = json.loads(text)
        self.assertEqual((result["quality_job"], result["cpu_job"]), (9500, 9330))
        self.assertEqual((result["checkpoints"], result["evaluations"]), (4, 20))
        self.assertEqual(result["seeds"], list(range(5)))
        self.assertEqual(result["targets"], 4)
        self.assertTrue(result["index_receiver_384"])
        self.assertEqual(result["index_smoke_job"], 9157)
        self.assertEqual([r["index_first"] for r in result["pairs"]], [False, True])
        self.assertEqual(json.loads(self.export().stdout), result)
        for pair, jobs in zip(
            result["pairs"], ((9437, 9438), (9465, 9464)), strict=True
        ):
            self.assertEqual([r["seed"] for r in pair["per_seed"]], list(range(5)))
            self.assertEqual((pair["control_job"], pair["index_job"]), jobs)
            for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
                self.assertAlmostEqual(row["delta"], (jobs[1] - jobs[0]) / 1000)
                self.assertAlmostEqual(row["index"] - row["control"], row["delta"])
        self.assertNotEqual(self.worker().returncode, 0)

    def test_preflight(self):
        for option in (
            "--gres=gpu:nvidia_h100_80gb_hbm3:1",
            "--time=01:00:00",
            "--no-requeue",
        ):
            self.assertIn(f"#SBATCH {option}\n", BATCH.read_text())
        for first, worker in (
            ("../repeat-12345678", "worker-2"),
            (self.first.name, "worker-1,worker-2"),
            (self.second.name, "worker-2"),
        ):
            self.assertEqual(
                subprocess.run(
                    ["bash", SCRIPT, "dry", first, self.second.name, worker],
                    capture_output=True,
                ).returncode,
                2,
            )
        before = set(self.first.parent.iterdir())
        result = self.local("check")
        self.assertEqual(result.returncode, 0, result.stderr)
        for job in (9437, 9438, 9464, 9465):
            self.assertNotEqual(self.local("submit", FAILED=str(job)).returncode, 0)
        self.assertNotEqual(self.local("submit", worker="worker-3").returncode, 0)
        with replaced(self.second / "submission/ids", "9464", "9465"):
            self.assertNotEqual(self.local("submit").returncode, 0)
        self.assertEqual(set(self.first.parent.iterdir()), before)

    def test_all_receipts_are_pinned(self):
        pins = self.out / "runner.sha256"
        self.assertEqual((self.out / "argument").read_text().strip(), rerun.sha(pins))
        paths = [self.out / name for name in (*FILES, "config")]
        for root, jobs in zip((self.first, self.second), driver.JOBS, strict=True):
            paths.append(root / "plan.json")
            paths.extend(
                root / side / f"runs/compare-cueq-384-{job}/verified.json"
                for side, job in zip(driver.SIDES, jobs, strict=True)
            )
        self.assertEqual(
            pins.read_text().splitlines(),
            [f"{rerun.sha(p)}  {p.name if p.parent == self.out else p}" for p in paths],
        )

    def test_reverse_ledger_and_source(self):
        for path, old, new in (
            (
                self.second / "submission/ids",
                "candidate clean-1 9464\nbaseline clean-1 9465",
                "baseline clean-1 9465\ncandidate clean-1 9464",
            ),
            (
                self.first / "baseline/src/scripts/openbind/profiling/quality.py",
                "import os",
                "# changed",
            ),
            (
                self.second / "candidate/src" / driver.zip_index.SOURCE,
                "_split_ordered_groups",
                "_wrong",
            ),
            (
                self.second / "candidate/runs/compare-cueq-384-9464/dispatch.json",
                "_split_ordered_groups",
                "_wrong",
            ),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                self.assertNotEqual(self.local("check").returncode, 0)

    def test_tampering_rejected(self):
        first = self.first / "baseline/runs/compare-cueq-384-9437"
        slot = driver.panel.folder(self.out, 2, "candidate", 4)
        for path, old, new in (
            (first / "checkpoints/epoch.ckpt", "9437", "9363"),
            (
                self.second / "plan.json",
                '"index_first": true',
                '"index_first": false',
            ),
            (slot / "checked.json", '"quality_job": 9500', '"quality_job": 9501'),
            (slot / "scores.json", '"seed": 4', '"seed": 3'),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                result = self.export()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertEqual(
                    result.stderr.strip(), "Index panel verification failed"
                )
