"""Rehearse all ten scores locally with the original panel's GPU and Slurm stubs."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import (
    compare_runs,
    rerun,
    stack_seed_audit,
    test_zip16_quality,
    test_zip_receive,
    test_zip_seed_freeze,
    zip_compare,
)
from scripts.openbind.profiling import zip_seed_freeze_quality as panel
from scripts.openbind.profiling.test_graph_depth import fixture, replaced, write

timing = panel.timing
NAME = "repeat-AbCd1234"
JOB = "95003"


def campaign(cls, stage):
    test_zip16_quality.fixture(stage)
    for name in ("sbatch", "srun", "stub.py"):
        path = stage / name
        path.write_text(path.read_text().replace("zip16_quality", "zip_freeze_quality"))
    for command, body in {
        "squeue": 'echo "${PENDING:-}"',
        "scontrol": 'echo "$3"',
        "sacct": """if [[ $1 == -nXP ]]; then
    echo "$3|COMPLETED|0:0|8|1|39|96G|cpu=8,gres/gpu=${GPUS:-1}"
elif [[ $3 == "${FAILED:-}" ]]; then
    echo 'FAILED|1:0'
else
    echo 'COMPLETED|0:0'
fi""",
    }.items():
        path = stage / command
        path.write_text("#!/bin/bash\nset -eu\n" + body + "\n")
        path.chmod(0o700)
    cpu = test_zip_seed_freeze.cpu()
    proof = stage / timing.PROOF
    proof.parent.mkdir(parents=True)
    write(proof, cpu)
    cls.enterClassContext(patch.object(timing, "ROOT", stage))
    cls.enterClassContext(patch.object(timing, "CPU_SHA", rerun.sha(proof)))
    seed = timing.pilot()
    scratch = stage / "fixture"
    scratch.mkdir()
    attempt, _ = fixture(scratch, "clean-1", "95000", 12)
    seed["audit384_sha256"] = stack_seed_audit._hash(
        json.loads((attempt / "audit.json").read_bytes())["epochs"], canonical=True
    )
    cls.enterClassContext(patch.object(timing, "pilot", return_value=seed))
    parent = stage / "runs/parent-cueq-384-9662"
    parent.mkdir(parents=True)
    write(
        parent / "verified.json",
        dict(global_step=200, next_epoch=1, sha256=seed["checkpoint_sha256"]),
    )
    root = stage / "profiling" / NAME
    root.mkdir(parents=True)
    timing.build(root)
    (root / "submission").mkdir()
    (root / "submission/ids").write_text(
        "candidate clean-1 95001\ncandidate clean-2 95002\n"
    )
    attempts = []
    with patch.object(
        zip_compare, "proof", return_value=zip_compare.counts(cpu["stream"])
    ):
        for i in (1, 2):
            attempt, run, _ = test_zip_receive.arm(root, f"clean-{i}", 95000 + i, 6 - i)
            attempts.append(attempt)
            test_zip_seed_freeze.FreezeStage.update_arm(
                attempt, run, i == 2, seed["checkpoint_sha256"]
            )
            (run / "runtime-8399.sha256").write_bytes(
                (stage / "env/runtime-8399.sha256").read_bytes()
            )
            write(run / "summary.json", compare_runs.load_run(run)[0])
            checkpoint = run / "checkpoints/epoch.ckpt"
            checkpoint.parent.mkdir()
            checkpoint.write_text(run.name)
            checkpoint.with_name("last.ckpt").symlink_to(checkpoint.name)
            receipt = run / "verified.json"
            write(
                receipt,
                json.loads(receipt.read_bytes()) | dict(sha256=rerun.sha(checkpoint)),
            )
    for rank in range(8):
        path = f"rank-{rank}/receiver.json"
        shutil.copyfile(attempts[1] / path, attempts[0] / path)
    reader = root / "candidate/src" / timing.TOOLS / "zip_receive.py"
    output = subprocess.check_output(
        [sys.executable, "-BS", "-", "95001", "95002"],
        input=reader.read_bytes(),
        cwd=root,
        env=dict(PYTHONPATH="candidate/src"),
    )
    return root, json.loads(output)


class Quality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.root, cls.report = campaign(cls, cls.stage)
        out = cls.stage / "snapshot"
        out.mkdir()
        cls.digest = panel.build(out, NAME, cls.report).split()[-1]
        cls.script = (
            (out / panel.SCRIPT)
            .read_text()
            .split("<<'REMOTE'\n")[1]
            .split("\nREMOTE\n")[0]
        )
        cls.archive = subprocess.check_output(
            ["tar", "cf", "-", *panel.FILES, "timing.json"], cwd=out
        )
        cls.env = dict(
            PATH=f"{cls.stage}:/usr/bin:/bin",
            TEST_PYTHON=sys.executable,
            TEST_JOB=JOB,
            SBATCH_GPUS="8",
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
        args = ["bash", panel.BATCH, (cls.out / "argument").read_text().strip()]
        if not subprocess.run(
            args, cwd=cls.out, env=worker | dict(SLURM_GPUS_ON_NODE="2")
        ).returncode:
            raise AssertionError("Accepted multiple GPUs")
        result = subprocess.run(args, cwd=cls.out, env=worker)
        if result.returncode:
            raise AssertionError([p.read_text() for p in cls.out.glob("failure-*")])

    @classmethod
    def local(cls, action, job=JOB, **env):
        arg = cls.out.name if action == "read" else "worker-2"
        return subprocess.run(
            [
                "bash",
                "-c",
                cls.script,
                "bash",
                cls.stage,
                NAME,
                arg,
                action,
                cls.digest,
                job,
            ],
            input=cls.archive if action == "submit" else b"",
            env=cls.env | env,
            capture_output=True,
        )

    def test_read(self):
        self.assertEqual(self.local("check").returncode, 0)
        read = self.local("read")
        self.assertEqual(read.returncode, 0, read.stderr)
        row = json.loads(read.stdout)
        self.assertEqual(row, json.loads((self.out / "result.json").read_bytes()))
        self.assertEqual(
            [
                row[k]
                for k in (
                    "quality_job",
                    "train_seed",
                    "parent_job",
                    "audit_job",
                    "cpu_job",
                )
            ],
            [int(JOB), 43, 9662, 9634, 9676],
        )
        self.assertEqual(
            (row["checkpoints"], row["evaluations"], row["targets"]), (2, 10, 4)
        )
        self.assertEqual(row["seeds"], list(range(5)))
        self.assertEqual(
            (self.stage / "order").read_text().splitlines(),
            [f"{side} {s}" for s in range(5) for side in ("baseline", "candidate")],
        )
        (pair,) = row["pairs"]
        self.assertEqual((pair["control_job"], pair["scheduled_job"]), (95001, 95002))
        self.assertAlmostEqual(pair["selection"]["delta"], 0.001)
        for text in (
            "sha256",
            str(self.stage),
            NAME,
            "gc_boundaries",
            "candidate_traffic",
        ):
            self.assertNotIn(text, read.stdout.decode())
        batch = (self.out / panel.BATCH).read_text()
        self.assertIn("--time=00:39:00", batch)
        self.assertIn("--gres=gpu:nvidia_h100_80gb_hbm3:1", batch)

    def test_reject_inputs(self):
        for update in (
            dict(train_seed=42),
            dict(cpu_job=9330),
            dict(gc_freeze_384=False),
            dict(candidate_traffic_per_run={}),
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                panel.qualification(self.report | update)
        previous = set(self.root.parent.iterdir())
        for action, env in (
            ("submit", dict(PENDING="worker-2")),
            ("check", dict(FAILED="95002")),
            ("read", dict(job="95004")),
            ("read", dict(GPUS="2")),
        ):
            result = self.local(action, **env)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, b"")
        self.assertEqual(previous, set(self.root.parent.iterdir()))

    def test_changed_evidence(self):
        endpoint = (
            self.root / "candidate/runs/compare-cueq-384-95002/checkpoints/epoch.ckpt"
        )
        slot = self.out / "round-1/quality/candidate/4/checked.json"
        for path, before, after in (
            (self.root / "plan.json", '"train_seed": 43', '"train_seed": 42'),
            (self.out / "timing.json", '"cpu_job": 9676', '"cpu_job": 9330'),
            (self.out / "result.json", '"train_seed":43', '"train_seed":42'),
            (endpoint, "95002", "95001"),
            (slot, JOB, "95004"),
            (
                self.root / "candidate/cueq-384-off.job95002/rank-2/freeze-counts.json",
                '"transition_ns": 100',
                '"transition_ns": 101',
            ),
        ):
            with self.subTest(path=path), replaced(path, before, after):
                result = self.local("read")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")
