"""Test the private index prefix with local transport and Slurm stubs."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import index16_launch as run
from scripts.openbind.profiling import test_stack16_launch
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
            "sbatch": 'echo "$@" >> "$STAGE/calls"; echo 100',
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

    def test_aggregate(self):
        from scripts.openbind.profiling import verify_index_batch
        from scripts.openbind.profiling.test_index16_proof import rows

        root = run.rerun.ROOT / "docs/research/profiling/hopper-20261225"
        data = json.loads((root / "stack-compile-768-2x8-smoke.json").read_text())
        rank_rows = [rows(rank) for rank in range(16)]
        counts = [verify_index_batch.validate(r, i) for i, r in enumerate(rank_rows)]
        index = {k: sum(r[k] for r in counts) for k in counts[0]}
        data.update(
            job=9900,
            per_rank=rank_rows,
            first_calls=4,
            index=index,
            matched_prefix_heights=80,
            reference_jobs=[9367, 9368],
        )
        self.assertEqual(run.validate(data, 9900), data)
        for edits in (
            dict(job=9899),
            dict(first_calls=4.0),
            dict(first_calls=2),
            dict(index=index | dict(batch_fallbacks=79)),
            dict(index=index | dict(calls=80.0)),
            dict(per_rank=rank_rows[::-1]),
            dict(matched_prefix_heights=79),
            dict(minimum_height=411),
            dict(first_update_seconds=float("nan")),
            dict(chunk_errors_max=data["chunk_errors_max"] | dict(loss_l2=2e-5)),
            dict(backward_l2_max=data["backward_l2_max"] | dict(bias=2e-5)),
            dict(reference_jobs=[9368, 9367]),
            dict(path="extra"),
        ):
            with self.subTest(keys=list(edits)), self.assertRaises(ValueError):
                run.validate(data | edits, 9900)

    def test_submit(self):
        ledger = self.stage / "calls"
        self.assertFalse(ledger.exists())
        for env in (dict(BUSY=HOSTS[0]), dict(PENDING=HOSTS[1])):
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
        with self.assertRaises(ValueError):
            run.verify(plan | dict(launcher_sha256="0" * 64))
        (line,) = ledger.read_text().splitlines()
        for flag in (
            "-t 00:20:00",
            "-N2 -n16 --ntasks-per-node=8",
            "worker-0,worker-1",
            "prof-turbo-768-markers",
        ):
            self.assertIn(flag, line)
        test_stack16_launch.ScaleLaunch.check_worker_prefix(self, self.stage, line)
        (self.attempt / "partial-verified").rename(self.attempt / "unchecked")
        self.assertNotEqual(self.invoke("--submit").returncode, 0)
        self.assertEqual(ledger.read_text().splitlines(), [line])
