"""Rehearse one fixed-world placement without a scheduler."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import collect, rerun


class PlacementRunTest(unittest.TestCase):
    def test_single_job(self):
        for nodes, per in ((4, 4), (2, 8)):
            with self.subTest(nodes=nodes), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                plan = rerun.prepare(
                    root,
                    "suite",
                    rerun.BASE,
                    1,
                    candidate="cueq",
                    turbo_runtime=8399,
                    experiment="prefetch-8",
                )
                plan.update(
                    nodes=nodes,
                    per_node=per,
                    train_seed=42,
                    parent_job=8433,
                    audit_job=8431,
                )
                manifests = plan["manifests"].copy()
                rerun.placement_plan(root, plan)
                collect.check_sources(root, plan)
                for side in ("baseline", "candidate"):
                    self.assertEqual(
                        manifests[side + "/core"], plan["manifests"][side + "/core"]
                    )
                    self.assertNotEqual(
                        manifests[side + "/helpers"],
                        plan["manifests"][side + "/helpers"],
                    )
                self.assertEqual(plan["case"], "placement")
                self.assertEqual(plan["observe"], 1)
                self.assertEqual(plan["jobs"], [["candidate", "placement", "off"]])
                (root / "plan.json").write_text(json.dumps(plan))
                result = subprocess.run(
                    ["bash", "run_pair.sh", "dry"],
                    cwd=root,
                    check=True,
                    text=True,
                    capture_output=True,
                )
                self.assertIn("Placement continuation", result.stdout)
                (command,) = (root / "submission/commands").read_text().splitlines()
                for token in (
                    f"-N{nodes}",
                    "-n16",
                    f"--ntasks-per-node={per}",
                    f"--gres=gpu:nvidia_h100_80gb_hbm3:{per}",
                    "00:55:00",
                ):
                    self.assertIn(token, command)
                path = Path((root / "candidate/plan/placement").read_text().strip())
                job = (path / "job").read_text()
                self.assertIn("verify_checkpoint.py", job)
                self.assertIn("check_audit.py", job)
                self.assertIn('cd "$C/src"', job)
                self.assertIn('touch "$ATTEMPT/verified"', job)

    def test_guards(self):
        cmd = [
            sys.executable,
            "-B",
            str(rerun.HERE / "rerun.py"),
            "--candidate-backend",
            "cueq",
            "--turbo-runtime",
            "8399",
            "--experiment",
            "prefetch-8",
            "--parent-job",
            "8433",
            "--audit-job",
            "8431",
            "--per-node",
            "4",
            "--node",
            "worker-0,worker-1,worker-2,worker-3",
        ]
        for extra in (
            [],
            ["--placement-only", "--crop", "640"],
            ["--placement-only", "--per-node", "8"],
            ["--placement-only", "--node", "worker-1,worker-1,worker-2,worker-3"],
            ["--placement-only", "--seeds", "5"],
            ["--placement-only", "--profile"],
        ):
            result = subprocess.run(cmd + extra, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
