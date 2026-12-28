"""Run the ZIP rehearsal and staging code with a local, simulated scheduler."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling.test_zip_results import campaign

HERE = Path(__file__).resolve().parent


class ZipShellTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        for file in ("pilot.env", "env/runtime-8399.tar", "env/runtime-8399.sha256"):
            path = root / file
            path.parent.mkdir(exist_ok=True)
            path.write_text('STAGE="$PWD"\n')
        cls.storage = root / "profiling"
        cls.storage.mkdir()
        cls.source = campaign(cls.storage / "repeat-12345678", 12)
        cls.env = dict(
            os.environ,
            OF3_HOST="simulated",
            OF3_STAGE="/data/test",
            PATH=str(root) + os.pathsep + os.environ["PATH"],
            FIXTURE=str(root),
        )
        for name, code in {
            "ssh": """#!/usr/bin/env python3
import os,shlex,sys
args=shlex.split(sys.argv[-1])
assert sys.argv[-2]=="simulated" and args[4]=="/data/test"
args[4]=os.environ["FIXTURE"]
os.execvp("bash",args)
""",
            "sacct": "#!/bin/bash\necho 'COMPLETED|0:0'\n",
            "sinfo": "#!/bin/bash\necho 'worker-2 gpu:nvidia_h100_80gb_hbm3:8'\n",
            "sbatch": "#!/bin/bash\nsha256sum --quiet -c runner.sha256 && echo 9\n",
        }.items():
            path = root / name
            path.write_text(code)
            path.chmod(0o700)

    def launch(self, action, job=7, worker="worker-2"):
        return subprocess.run(
            [
                "bash",
                str(HERE / "zip_quality.sh"),
                action,
                self.source.name,
                "12",
                str(job),
                worker,
            ],
            env=self.env,
            capture_output=True,
            text=True,
        )

    def test_rehearse_check_and_stage(self):
        for action in ("dry", "check"):
            trial = self.launch(action)
            self.assertEqual(trial.returncode, 0, trial.stderr)
        self.assertNotEqual(self.launch("submit", job=8).returncode, 0)
        self.assertNotEqual(self.launch("submit", worker="worker-6").returncode, 0)
        self.assertEqual(list(self.storage.glob("zip-eval-*")), [])
        staged = self.launch("submit")
        self.assertEqual(staged.returncode, 0, staged.stderr)
        (out,) = self.storage.glob("zip-eval-*")
        self.assertEqual((out / "id").read_text(), "9\n")
        self.assertEqual((out / "config").read_text(), "repeat-12345678 12 7\n")
        self.assertEqual(
            (out / "zip_quality.py").read_bytes(),
            (HERE / "zip_quality.py").read_bytes(),
        )

    def test_grouped_tail_observations(self):
        data = json.loads(
            subprocess.check_output(
                [sys.executable, "-B", "-S", "-", "--variation", "--decoder-details"],
                input=(HERE / "hopper_tails.py").read_bytes(),
                cwd=self.source,
                env=dict(self.env, PYTHONPATH=str(self.source / "candidate/src")),
            )
        )
        self.assertEqual(data["clip_frequency"][0][0], 1600)
        self.assertEqual([row["job"] for row in data["cadence"]], [1, 4, 5, 2, 3, 6])
        self.assertEqual(data["cadence"][2]["cap_5"]["over_s"], 180)
        self.assertIsNone(data["cadence"][0]["cap_5"]["above"]["watts"])
