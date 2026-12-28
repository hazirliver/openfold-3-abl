"""Test the timed two-host indexing jobs with local transport and Slurm stubs."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import index16_pair as pair
from scripts.openbind.profiling import index16_pair_launch as run
from scripts.openbind.profiling.test_index16_pair import prefix
from scripts.openbind.profiling.test_stack16 import campaign_fixture, stage_fixture
from scripts.openbind.profiling.test_stack16_delivery import ArchiveJob

HOSTS = ["worker-0", "worker-1"]


class Launch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.folder = run.stage(tmp / "private")
        cls.stage = stage = tmp / "sim"
        stage.mkdir()
        stage_fixture(stage)
        _, cls.attempt, prior = campaign_fixture(stage, ArchiveJob(9367))
        campaign_fixture(stage, ArchiveJob(9368), prior)
        _, cls.index, _ = prefix(stage)
        tools = tmp / "bin"
        tools.mkdir()
        for name, cmd in {
            "ssh": '[[ ${@: -2:1} == simulated ]] && exec bash -c "${!#}"',
            "squeue": 'if [[ "${5}" == "${PENDING:-}" ]]; then echo 123; fi',
            "sinfo": (
                'if [[ " $* " == *" -n "* ]]; then '
                'if [[ "${7}" != "${BUSY:-}" ]]; then echo "${7} h100:8"; fi; '
                "else echo worker-0 h100:8; echo worker-1 h100:8; fi"
            ),
            "sbatch": (
                'echo "$@" >> "$STAGE/calls"; '
                'echo "$((9900+$(wc -l < "$STAGE/calls")))"'
            ),
        }.items():
            path = tools / name
            path.write_text("#!/bin/bash\nset -eu\n" + cmd + "\n")
            path.chmod(0o700)
        (stage / "pilot.env").write_text('STAGE="$PWD"\n')
        cls.env = dict(
            OF3_HOST="simulated",
            OF3_STAGE=str(stage),
            PATH=str(tools) + os.pathsep + os.environ["PATH"],
            HOME=str(tmp),
        )

    def invoke(self, *opts, **env):
        return subprocess.run(
            [*run.command(self.folder, HOSTS), *opts],
            env=self.env | env,
            capture_output=True,
            text=True,
            cwd=self.folder.parents[2],
        )

    def test_workers(self):
        for bad in (
            ["auto", "worker-1"],
            HOSTS * 2,
            ["worker-0"] * 2,
            ["worker-0", "worker-11"],
            ["worker-1"],
        ):
            with self.subTest(hosts=bad), self.assertRaises(ValueError):
                run.command(self.folder, bad)

    def test_submit(self):
        ledger = self.stage / "calls"
        self.assertFalse(ledger.exists())
        for env in (dict(BUSY=HOSTS[1]), dict(PENDING=HOSTS[0])):
            with self.subTest(env=env):
                result = self.invoke("--submit", **env)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Placement unavailable", result.stderr)
                self.assertFalse(ledger.exists())
        result = self.invoke("--check")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(ledger.exists())
        result = self.invoke("--submit")
        self.assertEqual(result.returncode, 0, result.stderr)
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        run.verify(plan)
        run.evidence()
        with self.assertRaises(ValueError):
            run.verify(plan | dict(launcher_sha256="0" * 64))
        lines = ledger.read_text().splitlines()
        self.assertEqual(len(lines), 2)
        for i, line in enumerate(lines):
            for flag in (
                "-t 01:15:00",
                "-N2 -n16 --ntasks-per-node=8",
                "-w worker-0,worker-1",
                "prof-turbo-768-off",
                "compare turbo 768 parent-native-384-8433 high",
            ):
                self.assertIn(flag, line)
            self.assertEqual("afterok:9901" in line, bool(i))
            self.assertEqual("--kill-on-invalid-dep=yes" in line, bool(i))
            job = Path(line.split()[-6])
            script = job.read_text()
            self.assertEqual(script.count(f"exec python {pair.TOOLS}/{pair.ENTRY}"), 1)
            self.assertEqual(
                script.count("python -m scripts.openbind.profiling.index16_pair "), 1
            )
            self.assertNotIn("stack16_delivery_rank.py", script)
            self.assertNotIn("stack16_optimizer_rank.py", script)
            subprocess.run(["bash", "-n", job], check=True)
            root = job.parents[2]
            self.assertEqual(job.parent.parent.name, pair.SIDES[i])
            self.assertEqual(json.loads((root / "plan.json").read_bytes()), plan)
            self.assertEqual(
                (root / "submission/ids").read_text().splitlines(),
                [
                    "baseline candidate-scale-control 9901",
                    "candidate candidate-scale-indexed 9902",
                ],
            )
        (self.index / "partial-verified").rename(self.index / "unchecked")
        self.assertNotEqual(self.invoke("--submit").returncode, 0)
        self.assertEqual(ledger.read_text().splitlines(), lines)
