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
                *(
                    f"stage/runs/ref/replay/epoch-00001/rank-{i:05d}.pt"
                    for i in range(8)
                ),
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
            (root / "openfold3/__init__.py").chmod(0o755)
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

            def fixture(parent, audit, world):
                (parent / "runner.yaml").write_text("data_seed: 42\n")
                (parent / "summary.json").write_text(
                    json.dumps(
                        dict(
                            complete=True,
                            finite=True,
                            world_size=world,
                            start_step=0,
                            end_step=200,
                            updates=200,
                        )
                    )
                )
                (parent / "verified.json").write_text(
                    json.dumps(dict(global_step=200, next_epoch=1, sha256="a" * 64))
                )
                for rank in range(world):
                    (audit / f"rank-{rank:05d}.jsonl").write_text(
                        "".join(
                            json.dumps(
                                dict(
                                    rank=rank,
                                    epoch=i // 200,
                                    batch_idx=i % 200,
                                    tokens=384,
                                    valid_tokens=200,
                                    datapoint_index=i,
                                    pdb_id=["test"],
                                    preferred_chain_or_interface=["A"],
                                    crop_sha256="a" * 64,
                                )
                            )
                            + "\n"
                            for i in range(400)
                        )
                    )

            fixture(stage / "runs/ref", stage / "pilot", 8)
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

            # The default suite schedules the stock snapshots, the working tree,
            # then timing analysis and a separate reference-only quality job.
            cmd.remove("S02")
            cmd.extend(["--candidate-backend", "triton", "--seeds", "1"])
            result = submit()
            self.assertEqual(result.returncode, 0, result.stderr)
            (suite,) = set((stage / "profiling").glob("repeat-*")) - {dest}
            ids = (suite / "submission/ids").read_text().splitlines()
            self.assertEqual(
                [line.split()[1] for line in ids],
                [
                    "native-1",
                    "triton-1",
                    "cueq-1",
                    "candidate-1",
                    "candidate-2",
                    "cueq-2",
                    "triton-2",
                    "native-2",
                    "timing",
                    "quality",
                ],
            )
            for line in ids[:-2]:
                side, key, _ = line.split()
                d = Path((suite / side / "plan" / key).read_text().strip())
                backend = "triton" if side == "candidate" else key.split("-")[0]
                self.assertEqual(
                    (d / "config").read_text().split()[:3], [backend, "384", "off"]
                )
            calls = (stage / "calls").read_text().splitlines()[7:]
            self.assertIn("quality.sbatch", calls[-1])
            for i, line in enumerate(calls[1:], 8):
                self.assertIn(f"--dependency=afterok:{i}", line)

            cmd.extend(["--turbo-runtime", "1"])
            self.assertIn("Select a TurboPairFormer runtime", submit().stderr)
            (stage / "env/installed-1.txt").write_text("turbopairformer==0.1.3.post1\n")
            result = submit()
            self.assertEqual(result.returncode, 0, result.stderr)
            (expanded,) = set((stage / "profiling").glob("repeat-*")) - {dest, suite}
            plan = json.loads((expanded / "plan.json").read_text())
            self.assertEqual(len(plan["jobs"]), 14)
            self.assertEqual(plan["observe"], 1)
            self.assertEqual(
                (expanded / "submission/profiles").read_text().count("profile"), 2
            )
            self.assertEqual(
                plan["profiles"][1], ["candidate", "candidate-profile", "nsys"]
            )
            self.assertEqual(plan["arms"][3:6], ["turboatt", "turbomul", "turbo"])
            for arm in plan["arms"][3:6]:
                job = Path((expanded / f"baseline/plan/{arm}-1").read_text().strip())
                self.assertEqual(
                    (job / "config").read_text().split()[:3], [arm, "384", "off"]
                )
            del cmd[cmd.index("--pairs") :]
            cmd.extend(["--turbo-runtime", "1", "--turbo-smoke"])
            result = submit()
            self.assertEqual(result.returncode, 0, result.stderr)
            (smoke,) = set((stage / "profiling").glob("repeat-*")) - {
                dest,
                suite,
                expanded,
            }
            self.assertEqual(
                len((smoke / "submission/ids").read_text().splitlines()), 1
            )
            job = Path((smoke / "baseline/plan/smoke").read_text().strip())
            self.assertEqual(
                (job / "config").read_text().strip(), "turbo 384 markers 202 204 205 0"
            )
            cmd.remove("--turbo-smoke")
            cmd.extend(["--node", "alpha,beta", "--expandable"])
            self.assertIn("--parent-job", submit().stderr)
            cmd.extend(["--per-node", "4"])
            result = submit()
            self.assertEqual(result.returncode, 0, result.stderr)
            calls = (stage / "calls").read_text().splitlines()
            self.assertIn(
                "-N2 -n8 --ntasks-per-node=4 --gres=gpu:nvidia_h100_80gb_hbm3:4",
                calls[-3],
            )
            self.assertIn("-w alpha,beta", calls[-3])
            self.assertIn("-w alpha ", calls[-1])
            cmd[-1] = "8"
            cmd.extend(["--parent-job", "22", "--audit-job", "23"])
            from shutil import copytree

            parent = stage / "runs/parent-native-384-22"
            copytree(stage / "runs/ref", parent)
            (stage / "audit-23").mkdir()
            self.assertIn("rank 8", submit().stderr)
            for i in range(8, 16):
                (parent / f"replay/epoch-00001/rank-{i:05d}.pt").write_text("test")
            self.assertIn("Bad ranks", submit().stderr)
            fixture(parent, stage / "audit-23", 16)
            (parent / "verified.json").write_text("{}")
            self.assertIn("global_step", submit().stderr)
            fixture(parent, stage / "audit-23", 16)
            result = submit()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(
                "-N2 -n16 --ntasks-per-node=8",
                (stage / "calls").read_text().splitlines()[-3],
            )
            before = set((stage / "profiling").glob("repeat-*"))
            cmd.extend(
                ["--name", "test-change", "--expect-call", "openfold3.new:forward"]
            )
            result = submit()
            self.assertEqual(result.returncode, 0, result.stderr)
            (named,) = set((stage / "profiling").glob("repeat-*")) - before
            plan = json.loads((named / "plan.json").read_text())
            self.assertEqual(plan["name"], "test-change")
            self.assertEqual(plan["jobs"][0][0], "candidate")
            self.assertEqual(plan["expected_calls"], ["openfold3.new:forward"])
            from scripts.openbind.profiling.collect import check_sources

            check_sources(named, plan)
            self.assertNotIn("old mode", (named / "candidate.patch").read_text())
            subprocess.run(
                ["git", "apply", "-p3", str(named / "candidate.patch")],
                cwd=named / "baseline/src",
                env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(named)),
                check=True,
            )
            self.assertEqual(
                (named / "baseline/src/openfold3/new.py").read_text(), "new"
            )
            (named / "candidate.patch").write_text("tampered")
            with self.assertRaisesRegex(ValueError, "patch changed"):
                check_sources(named, plan)
            cmd.append("--screen")
            before = set((stage / "profiling").glob("repeat-*"))
            result = submit()
            self.assertEqual(result.returncode, 0, result.stderr)
            (screen,) = set((stage / "profiling").glob("repeat-*")) - before
            plan = json.loads((screen / "plan.json").read_text())
            self.assertEqual(plan["arms"], ["native", "candidate"])
            self.assertEqual(plan["seeds"], [0])
            self.assertNotIn("profiles", plan)
            self.assertEqual(plan["observe"], 1)
            self.assertEqual(
                len((screen / "submission/ids").read_text().splitlines()), 4
            )
