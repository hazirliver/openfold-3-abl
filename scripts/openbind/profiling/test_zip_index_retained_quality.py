"""Offline retained-pair rehearsal. Only the scheduler, runtime and scores are fake."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import hopper_scorecard as card
from scripts.openbind.profiling import rerun
from scripts.openbind.profiling import test_zip_reuse_quality as fixture
from scripts.openbind.profiling import zip_index_retained_quality as panel
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_zip_suffix import calls, marker

JOBS = (97001, 97002)


def campaign(stage):
    prepare, arm = rerun.prepare, fixture.fake_arm

    def retained(*args, **kwargs):
        del kwargs["zip_reuse_pair"]
        return prepare(*args, **kwargs)

    def train(root, side, job, dry):
        attempt, run, obs = arm(root, side, job, dry)
        for path in attempt.glob("rank-*/reuse-counts.json"):
            path.unlink()
        with (attempt / "job.log").open("a") as log:
            log.writelines(marker(r) for r in range(8))
        raw = calls("candidate")
        if side == "candidate":
            raw.update({rerun.INDEX_CALL: 8, "_checked_index_batch": 4})
        write(run / "dispatch.json", raw)
        return attempt, run, obs

    with (
        patch.object(rerun, "prepare", retained),
        patch.object(fixture.zip_reuse_pair, "adapt", panel.pair.adapt),
        patch.object(fixture, "fake_arm", train),
    ):
        result = fixture.campaign(stage, JOBS)
    for name in ("srun", "sbatch", "stub.py"):
        path = stage / name
        path.write_text(path.read_text().replace("zip_reuse_quality", panel.NAME))
    queue = stage / "squeue"
    queue.write_text('#!/bin/bash\necho "${PENDING:-}"\n')
    queue.chmod(0o700)
    control = stage / "scontrol"
    control.write_text('#!/bin/bash\necho "$3"\n')
    control.chmod(0o700)
    account = stage / "sacct"
    account.write_text(
        account.read_text().replace(
            "if [[ $3",
            """if [[ $1 == -nXP ]]; then
    echo "$TEST_JOB|COMPLETED|0:0|8|1|39|96G|gres/gpu=1"
elif [[ $3""",
        )
    )
    return result


class Panel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.root, cls.arms = campaign(stage)
        private = stage / "panel"
        private.mkdir()
        cls.digest = panel.build(private, cls.root.name, *JOBS).split()[-1]
        cls.script = private / panel.SCRIPT
        cls.env = dict(
            PATH=str(stage) + os.pathsep + os.environ["PATH"],
            TEST_JOB=str(fixture.QUALITY),
            TEST_PYTHON=sys.executable,
        )
        # Run just the generated here-document in the fixture, without SSH.
        cls.remote = (
            cls.script.read_text().split("<<'REMOTE'\n")[1].split("\nREMOTE\n")[0]
        )
        cls.tar = subprocess.check_output(["tar", "cf", "-", *panel.FILES], cwd=private)
        submit = cls.local("submit")
        if submit.returncode:
            raise AssertionError(submit.stderr)
        folder, job = submit.stdout.decode().splitlines()
        cls.out = cls.root.parent / folder
        result = subprocess.run(
            ["bash", panel.FILES[-1], (cls.out / "argument").read_text().strip()],
            cwd=cls.out,
            env=cls.env
            | dict(
                STAGE=str(stage),
                RUNTIME="8399",
                SLURM_JOB_ID=job,
                SLURM_SUBMIT_DIR=str(cls.out),
                SLURM_NTASKS="1",
                SLURM_JOB_NUM_NODES="1",
                SLURM_GPUS_ON_NODE="1",
                SLURM_CPUS_PER_TASK="8",
            ),
        )
        if result.returncode:
            raise AssertionError([p.read_text() for p in cls.out.glob("failure-*")])

    @classmethod
    def local(cls, action="read", jobs=JOBS, quality=fixture.QUALITY, **env):
        worker = cls.out.name if action == "read" else "worker-2"
        return subprocess.run(
            [
                "bash",
                "-c",
                cls.remote,
                "bash",
                cls.root.parents[1],
                cls.root.name,
                worker,
                action,
                cls.digest,
                panel.READER,
                panel.OVERLAY,
                *map(str, jobs),
                str(quality),
            ],
            env=cls.env | env,
            capture_output=True,
            input=cls.tar if action == "submit" else b"",
        )

    def test_paired_export(self):
        result = self.local()
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data, json.loads((self.out / "result.json").read_bytes()))
        self.assertNotIn(self.root.name.encode(), result.stdout)
        self.assertNotIn(b"reuse", result.stdout)
        self.assertIs(data["retained_index_384"], True)
        self.assertEqual(data["index_smoke_job"], 10056)
        self.assertEqual(data["quality_job"], fixture.QUALITY)
        self.assertEqual(data["retained_blocks"], 16)
        self.assertEqual(
            (data["checkpoints"], data["evaluations"], data["targets"]), (2, 10, 4)
        )
        self.assertEqual(data["seeds"], list(range(5)))
        (pair,) = data["pairs"]
        self.assertEqual((pair["control_job"], pair["index_job"]), JOBS)
        self.assertEqual(
            card.panel(card.RETAINED_INDEX._replace(jobs=JOBS), 384, data),
            (pair["selection"]["delta"], pair["rmsd"]["delta"]),
        )
        for row in (pair["selection"], pair["rmsd"], *pair["per_seed"]):
            self.assertAlmostEqual(row["delta"], row["index"] - row["control"])
            self.assertAlmostEqual(row["delta"], 0.001)

    def test_binding(self):
        self.assertEqual(self.local("check").returncode, 0)
        self.assertNotEqual(self.local("check", PENDING="worker-2").returncode, 0)
        for name, jobs in (("repeat-1234ABCD", JOBS), (self.root.name, JOBS[::-1])):
            cmd = ["bash", self.script, "dry", name, "worker-2", *map(str, jobs)]
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
        for args in (
            dict(jobs=JOBS[::-1]),
            dict(quality=97004),
            dict(FAILED=str(JOBS[0])),
        ):
            self.assertNotEqual(self.local(**args).returncode, 0)
        with tempfile.TemporaryDirectory() as tmp:
            for name, jobs in (
                (self.root.name, JOBS[::-1]),
                ("../bad", JOBS),
                (self.root.name, (10056, 97002)),
            ):
                with self.assertRaises(ValueError):
                    panel.build(Path(tmp), name, *jobs)

    def test_receipts(self):
        a, b = self.arms["baseline"], self.arms["candidate"]
        score = panel.original.panel.folder(self.out, 1, "baseline", 3)
        for path, old, new in (
            (a[1] / "checkpoints/epoch.ckpt", "97001", "97002"),
            (b[1] / "checkpoints/epoch.ckpt", "97002", "97001"),
            (a[0] / "job.log", "retained=16", "retained=0"),
            (a[1] / "dispatch.json", "_attention", "_checked_index_batch"),
            (b[1] / "dispatch.json", "_checked_index_batch", "other"),
            (b[0] / "rank-7/gc-counts.json", "{", "{ "),
            (self.root / "plan.json", panel.pair.CORE, "a" * 64),
            (self.root / "candidate/preflight/helpers", "zip_suffix.py", "other.py"),
            (
                self.root / "baseline/src" / panel.pair.reuse.TOOLS / "zip_suffix.py",
                "first_index_calls",
                "other",
            ),
            (score / "checked.json", "97003", "97004"),
            (self.out / "result.json", "97003", "97004"),
        ):
            with self.subTest(path=path), replaced(path, old, new):
                result = self.local()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")
