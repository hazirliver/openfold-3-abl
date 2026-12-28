"""Run the 384-token dry launcher in a disposable tree with synthetic CPU data."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import rerun, test_zip_seed_parity, zip_seed_freeze


class FreezeLaunch(unittest.TestCase):
    def test_local_only(self):
        script = rerun.HERE / "zip_seed_compare.sh"
        text = script.read_text()
        subprocess.run(["bash", "-n", script], check=True)
        remote = text.split("<<'REMOTE'\n", 1)[1].split("\nREMOTE\n", 1)[0]
        subprocess.run(["bash", "-n", "-c", remote], check=True)
        self.assertIn("stage", remote.lower())
        for action, worker in (("submit", "worker-11"), ("anything", "worker-1")):
            self.assertEqual(
                subprocess.run(["bash", script, action, worker], env={}).returncode, 2
            )

        fixtures = test_zip_seed_parity.SeedParity
        fixtures.setUpClass()
        self.addCleanup(fixtures.doClassCleanups)
        result = fixtures().compare(SLURM_JOB_ID="9676")
        self.assertEqual(result.returncode, 0, result.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root / zip_seed_freeze.PROOF
            source.parent.mkdir(parents=True)
            source.write_text(json.dumps(json.loads(result.stdout), indent=2) + "\n")
            path = root / script.relative_to(rerun.ROOT)
            path.parent.mkdir(parents=True)
            anchor = "plan = prep.build(root)"
            self.assertEqual(text.count(anchor), 1)
            path.write_text(
                text.replace(
                    anchor,
                    f"prep.ROOT = Path({str(root)!r})\n"
                    f"prep.CPU_SHA = {rerun.sha(source)!r}\n" + anchor,
                )
            )
            args = ["bash", path, "dry", "worker-2"]
            env = dict(PATH=os.environ["PATH"], PYTHONPATH=str(rerun.ROOT))
            run = subprocess.run(args, env=env, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("two dependent 8-H100 jobs", run.stdout)
            source.write_text("{}")
            run = subprocess.run(args, env=env, capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("Changed 9676 proof", run.stderr)
