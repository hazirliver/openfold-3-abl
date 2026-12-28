"""Local dry and launch fixtures. No Slurm, CUDA, data or network access."""

import re
import shutil
import subprocess
import unittest

from scripts.openbind.profiling import rerun
from scripts.openbind.profiling.test_replay_compare import write
from scripts.openbind.profiling.test_replay_probe import SMALL, LocalStage, executable


class DeliveryProbeTest(LocalStage, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        parent = cls.stage / "runs/parent-cueq-384-8051/replay/epoch-00001"
        for i in range(8):
            write(cls.stage / f"audit-8047/rank-{i:05d}.jsonl", "test")
            write(parent / f"rank-{i:05d}.pt", "test")
        # Keep the synthetic digest and modified launcher in the fixture only.
        source = cls.stage / "source/profiling"
        source.mkdir(parents=True)
        cls.probe = source / "delivery_probe.sh"
        digest = rerun.sha(cls.storage / SMALL[0] / "plan.json")
        for filename in ("delivery_probe.sh", "delivery_probe.sbatch"):
            body = (rerun.HERE / filename).read_text()
            body, n = re.subn(r"[a-f0-9]{64}  plan.json", digest + "  plan.json", body)
            assert n == 1
            (source / filename).write_text(body)
        for filename in (
            "delivery_parity.py",
            "prefetch_parity.py",
            "../audit_loader.py",
        ):
            shutil.copyfile(rerun.HERE / filename, source / filename)
        executable(
            cls.stage / "sacct",
            """#!/bin/bash
[[ $1 == -nXP && $2 == -j && $3 == 9360,9361 && $5 == JobID,State,ExitCode ]] || exit 1
echo '9360|COMPLETED|0:0'
echo "9361|${STATUS:-COMPLETED}|0:0"
""",
        )
        executable(
            cls.stage / "sbatch",
            """#!/bin/bash
set -eu
[[ $1 == --parsable && $2 == --chdir="$PWD" && $3 == -w && $4 == worker-2 ]]
[[ $5 == delivery_probe.sbatch && -z ${SBATCH_GRES:-} && -z ${SBATCH_GPUS:-} ]]
echo "$6  sha256sums" | sha256sum --quiet -c -
sha256sum --quiet -c sha256sums
echo 12345
""",
        )

    def cmd(self, action="submit", worker="worker-2", folder=SMALL[0], **env):
        return subprocess.run(
            ["bash", self.probe, action, worker, folder],
            cwd=self.stage,
            env=self.env | env,
            text=True,
            capture_output=True,
        )

    def test_fresh_and_bounded(self):
        dry = self.cmd("dry")
        self.assertEqual(dry.returncode, 0, dry.stderr)
        submit = self.cmd()
        self.assertEqual(submit.returncode, 0, submit.stderr)
        banner, directory, job = submit.stdout.splitlines()
        self.assertEqual(banner, dry.stdout.strip())
        self.assertRegex(directory, r"^delivery-[A-Za-z0-9]{8}$")
        folder = self.storage / directory
        self.assertEqual((folder / "id").read_text(), "12345\n")
        self.assertEqual(job, "12345")
        self.assertEqual(rerun.sha(folder / "sha256sums"), banner.split()[-1])
        batch = (folder / "delivery_probe.sbatch").read_text()
        for directive in (
            "nodes=1",
            "ntasks=8",
            "ntasks-per-node=8",
            "cpus-per-task=4",
            "gres=gpu:nvidia_h100_80gb_hbm3:1",
            "mem=256G",
            "time=01:00:00",
            "no-requeue",
        ):
            self.assertIn(f"#SBATCH --{directive}\n", batch)
        self.assertEqual(batch.count("srun "), 1)
        self.assertIn("--gpu-bind=none", batch)
        self.assertIn("for phase in sync receive", batch)
        self.assertLess(batch.index(" preflight "), batch.index("srun "))
        self.assertLess(batch.index("srun "), batch.index(" compare "))

    def test_gates(self):
        for kwargs in (
            dict(STATUS="FAILED"),
            dict(worker="worker-3"),
            dict(worker="worker-2,worker-3"),
            dict(folder="../repeat-private1"),
            dict(folder="repeat-87654321"),
        ):
            with self.subTest(kwargs=kwargs):
                self.assertNotEqual(self.cmd(**kwargs).returncode, 0)
