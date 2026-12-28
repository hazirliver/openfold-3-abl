"""Exercise the receiver panel locally with synthetic receipts and Slurm stubs."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun
from scripts.openbind.profiling import stack_receive_quality as driver
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_receiver_pair_reader import make_arm
from scripts.openbind.profiling.test_stack_placement_reader import campaign as reference
from scripts.openbind.profiling.test_zip16_quality import fixture

HERE = Path(__file__).parent
SCRIPT = HERE / "stack_receive_quality.sh"
BATCH = SCRIPT.with_suffix(".sbatch")
TOOLS = Path("scripts/openbind/profiling")
FILES = [
    TOOLS / (n + ".py")
    for n in (
        "stack_receive_quality",
        "receiver_pair",
        "zip_quality",
        "zip_results",
        "zip_compare",
        "zip_replay",
    )
] + [TOOLS / BATCH.name]
MODULE = "scripts.openbind.profiling.stack_receive_quality"


def campaign(stage, ref, i):
    root = stage / f"profiling/repeat-{i:08d}"
    root.mkdir(parents=True)
    plan = rerun.prepare(
        root,
        "suite",
        rerun.BASE,
        1,
        crop=768,
        candidate="turbo",
        candidate_name="stack-compile",
        turbo_runtime=8399,
        shared_prefetch=8,
        experiment="stack-compile",
        receiver_pair=True,
        receiver_loop=i == 2,
    )
    rerun.receiver_pair_plan(plan)
    write(root / "plan.json", plan)
    (root / "candidate/plan").mkdir()
    (root / "submission").mkdir()
    ledger = []
    for key, job in zip(driver.receiver_pair.KEYS, driver.JOBS[i - 1], strict=True):
        ledger.append(f"candidate {key} {job}\n")
        _, run, _ = make_arm(root, ref, key, job, 4, loop=i == 2)
        checkpoint = run / "checkpoints/epoch.ckpt"
        checkpoint.parent.mkdir()
        checkpoint.write_text(run.name)
        checkpoint.with_name("last.ckpt").symlink_to(checkpoint.name)
        proof = run / "verified.json"
        write(
            proof, driver.panel.graph.read(proof) | dict(sha256=rerun.sha(checkpoint))
        )
    (root / "submission/ids").write_text("".join(ledger))
    return root


def setup(stage):
    fixture(stage)
    parent = stage / "runs/parent-cueq-384-8051"
    parent.mkdir(parents=True)
    write(
        parent / "verified.json", dict(global_step=200, next_epoch=1, sha256="a" * 64)
    )
    path = stage / "sbatch"
    path.write_text(
        path.read_text().replace("zip16_quality.sbatch", str(TOOLS / BATCH.name))
    )
    path = stage / "stub.py"
    path.write_text(
        path.read_text().replace(
            "import zip16_quality as driver",
            "from scripts.openbind.profiling import stack_receive_quality as driver",
        )
    )
    (stage / "srun").write_text(
        """#!/bin/bash
set -eu
[[ $1 == -N1 && $2 == -n1 && $3 == --mpi=none ]]
[[ $4 == python && $5 == -B && $6 == -m ]]
[[ $7 == scripts.openbind.profiling.stack_receive_quality && $8 == score ]]
echo "$9 ${10} ${11}" >> "$STAGE/order"
exec python -B - "$8" "$9" "${10}" "${11}" < "$STAGE/stub.py"
"""
    )


class ReceiverPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        setup(cls.stage)
        ref = reference((cls.stage / rerun.PHASE_PROBE_REFERENCE).parents[2], 9310, 5)
        (ref[1] / "runtime-8399.sha256").write_bytes(
            (cls.stage / "env/runtime-8399.sha256").read_bytes()
        )
        write(ref[1] / "summary.json", compare_runs.load_run(ref[1])[0])
        cls.first, cls.second = (campaign(cls.stage, ref, i) for i in (1, 2))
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
        cls.tar = subprocess.check_output(
            ["tar", "cf", "-", *FILES], cwd=HERE.parents[2]
        )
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
            input=cls.tar
            if action == "submit"
            else (HERE / "receiver_pair.py").read_bytes(),
        )

    @classmethod
    def worker(cls):
        return subprocess.run(
            ["bash", TOOLS / BATCH.name, (cls.out / "argument").read_text().strip()],
            cwd=cls.out,
            env=cls.batch,
            capture_output=True,
        )

    def export(self):
        return subprocess.run(
            [sys.executable, "-B", "-S", "-m", MODULE, "export"],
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
        self.assertEqual((result["quality_job"], result["reference_job"]), (9500, 9310))
        self.assertEqual((result["checkpoints"], result["evaluations"]), (4, 20))
        self.assertEqual(result["seeds"], list(range(5)))
        self.assertEqual(
            (result["crop"], result["depth"], result["targets"]), (768, 8, 4)
        )
        self.assertEqual([r["receiver_loop"] for r in result["pairs"]], [False, True])
        self.assertEqual(json.loads(self.export().stdout), result)
        for pair, jobs in zip(result["pairs"], driver.JOBS, strict=True):
            self.assertEqual((pair["sync_job"], pair["receive_job"]), jobs)
            for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
                self.assertAlmostEqual(row["delta"], (jobs[1] - jobs[0]) / 1000)
                self.assertAlmostEqual(row["receive"] - row["sync"], row["delta"])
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
        for job in (9357, 9358, 9389, 9390):
            self.assertNotEqual(self.local("submit", FAILED=str(job)).returncode, 0)
        self.assertNotEqual(self.local("submit", worker="worker-3").returncode, 0)
        with replaced(self.second / "submission/ids", "9389", "9390"):
            self.assertNotEqual(self.local("submit").returncode, 0)
        evaluator = self.second / "baseline/src" / TOOLS / "quality.py"
        with replaced(evaluator, "import hashlib", "# changed"):
            self.assertNotEqual(self.local("check").returncode, 0)
        self.assertEqual(set(self.first.parent.iterdir()), before)

    def test_pinned_inputs(self):
        hashes = self.out / "runner.sha256"
        self.assertEqual((self.out / "argument").read_text().strip(), rerun.sha(hashes))
        entries = set(hashes.read_text().splitlines())
        paths = [*FILES, Path("config")]
        for root, jobs in zip((self.first, self.second), driver.JOBS, strict=True):
            paths.append(root / "plan.json")
            paths.extend(
                root / f"candidate/runs/compare-turbo-768-{job}/verified.json"
                for job in jobs
            )
        self.assertEqual(entries, {f"{rerun.sha(self.out / p)}  {p}" for p in paths})

    def test_tampering_rejected(self):
        first = self.first / "candidate/runs/compare-turbo-768-9357"
        slot = driver.panel.folder(self.out, 2, "candidate", 4)
        for path, old, new in (
            (first / "checkpoints/epoch.ckpt", "9357", "9356"),
            (
                self.second / "plan.json",
                '"receiver_loop": true',
                '"receiver_loop": false',
            ),
            (slot / "checked.json", '"quality_job": 9500', '"quality_job": 9501'),
            (slot / "scores.json", '"seed": 4', '"seed": 3'),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                result = self.export()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertEqual(
                    result.stderr.strip(), "Receiver panel verification failed"
                )
