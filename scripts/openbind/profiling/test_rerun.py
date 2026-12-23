"""Exercise snapshot, upload and dependencies with no network or real scheduler."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from shutil import copyfile

from scripts.openbind.profiling import rerun


class ExperimentTest(unittest.TestCase):
    def test_missing_campaign_helpers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            copyfile(rerun.HERE / "launch.sh", root / "launch.sh")
            for mode, helper in [
                ("cupti", "cupti.py"),
                ("perf", "host_perf.py"),
                ("case", "capture.py"),
            ]:
                with self.subTest(mode=mode):
                    result = subprocess.run(
                        ["bash", str(root / "launch.sh"), "native", "384", mode, "dry"],
                        env={"C": tmp, "PATH": os.defpath},
                        text=True,
                        capture_output=True,
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(helper, result.stderr)
                    self.assertIn("No job submitted", result.stderr)

    def test_changed_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / "stage"
            tools = root / "scripts/openbind/profiling"
            tools.mkdir(parents=True)
            for name in (*rerun.TOOLS, "run_pair.sh"):
                copyfile(rerun.HERE / name, tools / name)
            for name in rerun.PILOT:
                copyfile(rerun.HERE.parent / name, tools.parent / name)
            for name in (
                "docs/research/baseline.py",
                "pyproject.toml",
                "openfold3/__init__.py",
                "stage/pilot.verified",
                "stage/pilot.sha256",
                "stage/pilot/train_pdb_subset.yaml",
                "stage/env/runtime-1.tar",
                "stage/env/runtime-1.sha256",
                "stage/runs/ref/checkpoints/last.ckpt",
                "stage/runs/ref/verified.json",
                "stage/runs/ref/metrics/rank-00000.jsonl",
            ):
                file = root / name
                file.parent.mkdir(exist_ok=True, parents=True)
                file.write_text("original")
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(
                ["git", "add", "openfold3", "pyproject.toml"], cwd=root, check=True
            )
            subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=test",
                    "-c",
                    "user.email=test@example.invalid",
                    "commit",
                    "-qm",
                    "original",
                ],
                cwd=root,
                check=True,
            )
            (stage / "pilot.env").write_text(
                'STAGE="$PWD" RUNTIME=1 PARENT=ref CONTROL_A=ref AUDIT_384=pilot\n'
            )
            for name, script in {
                "ssh": 'exec bash -c "${!#}"',
                "sinfo": "echo node gpu:nvidia_h100_80gb_hbm3:8",
                "sbatch": 'echo "$@" >> "$STAGE/calls"\nwc -l < "$STAGE/calls"',
            }.items():
                exe = root / name
                exe.write_text("#!/bin/bash\n" + script + "\n")
                exe.chmod(0o700)
            cmd = [
                "python3",
                str(tools / "rerun.py"),
                "S02",
                "--base",
                "HEAD",
                "--host",
                "example.invalid",
                "--stage",
                str(stage),
                "--submit",
                "--pairs",
                "2",
            ]
            env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}")

            def submit():
                return subprocess.run(
                    cmd, cwd=root, env=env, text=True, capture_output=True
                )

            self.assertIn("No code changes", submit().stderr)
            self.assertFalse((stage / "calls").exists())
            (root / "openfold3/__init__.py").write_text("edited")
            (root / "openfold3/new.py").write_text("new")
            result = submit()
            self.assertEqual(result.returncode, 0, result.stderr)
            (dest,) = (stage / "profiling").glob("repeat-*")
            plan = json.loads((dest / "plan.json").read_text())
            self.assertEqual(
                set(plan["changes"]), {"openfold3/__init__.py", "openfold3/new.py"}
            )
            self.assertEqual(
                (dest / "baseline/src/openfold3/__init__.py").read_text(), "original"
            )
            self.assertEqual(
                (dest / "candidate/src/openfold3/__init__.py").read_text(), "edited"
            )
            ids = (dest / "submission/ids").read_text().splitlines()
            self.assertEqual(
                [line.split()[0] for line in ids],
                [
                    "baseline",
                    "candidate",
                    "candidate",
                    "baseline",
                    "baseline",
                    "candidate",
                    "analysis",
                ],
            )
            calls = (stage / "calls").read_text().splitlines()
            self.assertEqual(len(calls), 7)
            for i, line in enumerate(calls[1:], 1):
                self.assertIn(f"--dependency=afterok:{i}", line)
            for side in ("baseline", "candidate"):
                attempt = Path((dest / side / "plan/S02").read_text().strip())
                self.assertEqual(
                    (attempt / "config").read_text().strip(),
                    "native 384 nsys 232 238 244 0",
                )
