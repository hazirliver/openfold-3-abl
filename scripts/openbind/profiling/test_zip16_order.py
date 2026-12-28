"""Verify two-host decoder launch order and the dependency on a verified arm."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import rerun, zip16_stage


class TwoHostOrder(unittest.TestCase):
    def test_reversed_campaign(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            plan = rerun.prepare(
                root,
                "S01",
                rerun.BASE,
                1,
                zip_wide_12=True,
                zip16_pair=True,
                turbo_runtime=8399,
            )
            plan.update(
                nodes=2, per_node=8, train_seed=42, parent_job=8433, audit_job=8431
            )
            zip16_stage.decoder_first(root, plan)
            self.assertIs(plan["decoder_first"], True)
            (root / "plan.json").write_text(json.dumps(plan))
            subprocess.run(
                ["bash", "run_pair.sh", "dry"],
                cwd=root,
                capture_output=True,
                check=True,
            )
            first, second = (root / "submission/commands").read_text().splitlines()
            for cmd in (first, second):
                self.assertIn("-N2 -n16 --ntasks-per-node=8", cmd)
                self.assertIn("00:55:00", cmd)
            self.assertNotIn("afterok", first)
            self.assertIn("--dependency=afterok:100", second)
            self.assertIn("--kill-on-invalid-dep=yes", second)
            ledger = root / "submission/ids"
            self.assertEqual(
                ledger.read_text(), "candidate clean-1 100\nbaseline clean-1 101\n"
            )
            gate = (
                (rerun.HERE / "launch.sh")
                .read_text()
                .split("<<'TWO_HOST_ORDER'\n", 1)[1]
                .split("\nTWO_HOST_ORDER", 1)[0]
            )

            def check(side, dep):
                return subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-B",
                        "-S",
                        "-",
                        root / side / "src",
                        root,
                        root / side,
                        dep,
                    ],
                    input=gate,
                    text=True,
                    cwd=root,
                    capture_output=True,
                )

            ledger.write_text("candidate clean-1 100\n")
            self.assertEqual(check("baseline", "100").returncode, 0)
            self.assertNotEqual(check("baseline", "101").returncode, 0)
            self.assertNotEqual(check("candidate", "").returncode, 0)
            ledger.write_text("candidate clean-1 101\n")
            self.assertNotEqual(check("baseline", "101").returncode, 0)
            ledger.unlink()
            self.assertEqual(check("candidate", "").returncode, 0)
            self.assertNotEqual(check("baseline", "").returncode, 0)

    def test_reject_conflicting_options(self):
        for extra in ([], ["--zip16-pair", "--zip16-receive"]):
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-S",
                    rerun.HERE / "rerun.py",
                    "S01",
                    "--zip-wide-12",
                    "--decoder-first",
                    *extra,
                ],
                capture_output=True,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn(b"--decoder-first requires", proc.stderr)
