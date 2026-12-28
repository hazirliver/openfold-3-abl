"""Exercise the two full schedules with a trial-first ledger and installed control."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import test_stack_joint_pair as stock
from scripts.openbind.profiling import test_tpf_tri_pair as tri
from scripts.openbind.profiling import tpf_dual_pair as trial
from scripts.openbind.profiling.test_bias_norm_prefix import change
from scripts.openbind.profiling.test_tpf_dual_prefix import prior
from scripts.openbind.profiling.test_tpf_dual_timing import example

JOBS = (trial.SMOKE + 2, trial.SMOKE + 1)


def rows(rank, mode, recycles):
    if mode == "shadow":
        _, calls = prior()
        return [
            dict(rank=rank, step=i + 201, proof=calls[rank * 5 + i]) for i in range(5)
        ]
    return [
        dict(rank=rank, step=i, proof=example(r)) for i, r in enumerate(recycles, 201)
    ]


class DualPair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        holder = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.enterClassContext(
            patch.object(trial.prefix, "pins", return_value=trial.prefix.pins())
        )
        cls.tools, cls.prebuild = trial.scratch.stage(holder / "timing")
        upstream = trial.prefix.stage(holder / "prefix")
        receipt, _ = prior()

        def build(directory):
            stock.write(directory / "joint-build.json", receipt)

        class Run(stock.Timing):
            pass

        cls.addClassCleanup(Run.doClassCleanups)

        def smoke(home):
            script = tri.PREPARE.replace(", stack_joint_pair as pair", "")
            with patch.object(tri, "PREPARE", script):
                return tri.smoke(upstream.parents[2], home, build)

        def prepare(root, **kwargs):
            if kwargs != dict(receiver_pair=True):
                raise ValueError("Expected timing preparation")
            tri.stage(cls.tools.parents[2], root, "timing")
            return stock.pair.read(root / "plan.json")

        with (
            patch.object(stock, "JOBS", JOBS),
            patch.object(stock, "build", build),
            patch.object(stock, "example", rows),
            patch.object(tri, "trial", trial),
            patch.object(tri, "rows", rows),
            patch.object(
                stock,
                "upstream",
                smoke,
            ),
            patch.object(stock, "prepare", prepare),
            patch.object(stock.pair, "adapt", lambda root, plan: plan),
        ):
            Run.setUpClass()
        cls.stage, cls.root, cls.arms, cls.attempt = (
            Run.stage,
            Run.root,
            Run.arms,
            Run.smoke,
        )
        ledger = cls.root / "submission/ids"
        ledger.write_text("".join(ledger.read_text().splitlines(keepends=True)[::-1]))
        # The older test writer emits build and dispatch files in both arms.
        # Keep only the actual files expected for these two roles.
        original = cls.arms[0][0]
        (original / "joint-build.json").unlink()
        for path in original.glob("rank-*/joint-counts.json"):
            path.unlink()
        stock.write(cls.arms[1][0] / "joint-seconds.json", 530.0)

    def staged(self, code=None, args=JOBS, **env):
        return subprocess.run(
            [sys.executable, "-BS", "-", *map(str, args)],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH="candidate/src", **env),
            input=(self.tools / "stack_joint_pair.py").read_text()
            if code is None
            else code,
            text=True,
            capture_output=True,
            timeout=30,
        )

    postcheck = stock.Timing.postcheck

    def test_staged_rank_bindings(self):
        # Use all real role and manifest checks with inert bytes in place of ELF.
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        receipt, _ = prior()
        for name, builder in trial.prefix.builder.BUILDERS.items():
            directory = root / name
            directory.mkdir(mode=0o700)
            hashes = {}
            for key, stem in builder.NAMES.items():
                path = directory / (stem + builder.SUFFIX)
                path.write_text(stem)
                path.chmod(0o400)
                hashes[key] = trial.rerun.sha(path)
            manifest = directory / "build.json"
            stock.write(manifest, dict(receipt=receipt[name], binary_sha256=hashes))
            manifest.chmod(0o400)
        code = """
from pathlib import Path
import sys
from scripts.openbind.profiling import stack_joint_pair_rank as rank
folder, proc, mode = rank.role(Path(sys.argv[1]))
assert (folder, proc, mode) == (Path(sys.argv[2]), 4, sys.argv[3])
"""
        for i, key in enumerate(stock.pair.KEYS):
            folder, run = self.arms[i]
            env = dict(
                PAIR_ROOT=str(self.root),
                C=str(self.root / "candidate"),
                MODE="off",
                STOP="400",
                ARM="turbo",
                OF3_TRIANGLE_BACKEND="turbo",
                OF3_NODES="1",
                OF3_PER_NODE="8",
                OF3_TRAIN_SEED="42",
                OF3_AUDIT_RANKS="8",
                RUNTIME="8399",
                PARENT="parent-cueq-384-8051",
                SLURM_NTASKS="8",
                SLURM_JOB_NUM_NODES="1",
                SLURM_PROCID="4",
                SLURM_LOCALID="4",
                SLURM_JOB_ID=str(JOBS[i]),
                TORCHINDUCTOR_COMPILE_THREADS="2",
                OF3_OBSERVE=str(self.root / "observations" / key),
                ATTEMPT=str(folder),
                RUN_KEY=key,
            )
            args = (run / "runner.yaml", folder, key.removeprefix("candidate-joint-"))
            with patch.dict(os.environ, {}, clear=True):
                clean = self.staged(code, args, **env)
                built = self.staged(code, args, **env, OF3_TPF_JOINT=str(root))
            passed, failed = (built, clean) if i else (clean, built)
            self.assertEqual(passed.returncode, 0, passed.stderr)
            self.assertNotEqual(failed.returncode, 0)

    def test_dry_and_postcheck(self):
        commands = (self.root / "submission/commands").read_text().splitlines()
        self.assertEqual(len(commands), 2)
        self.assertNotIn("--dependency", commands[0])
        self.assertIn("--dependency=afterok:100", commands[1])
        self.assertIn("--kill-on-invalid-dep=yes", commands[1])
        for i, key in enumerate(stock.pair.KEYS):
            command = commands[1 - i]
            self.assertIn("-N1 -n8 --ntasks-per-node=8", command)
            self.assertIn("01:00:00", command)
            folder, _ = self.arms[i]
            script = (folder / "job").read_text()
            self.assertEqual(script.count('source "$ATTEMPT/tools/prebuild.sh"'), i)
            if i:
                self.assertEqual(
                    trial.rerun.sha(folder / "tools/prebuild.sh"), self.prebuild
                )
            else:
                self.assertFalse((folder / "tools/prebuild.sh").exists())
            check = self.postcheck(i, key)
            self.assertEqual(check.returncode, 0, check.stderr)
            self.assertNotEqual(self.postcheck(i, stock.pair.KEYS[1 - i]).returncode, 0)
        _, _, plan = trial._prepare(self.tools, "worker-2")
        self.assertEqual(plan["jobs"], stock.pair.read(self.root / "plan.json")["jobs"])

    def test_staged(self):
        result = self.staged()
        if result.returncode:
            result = self.staged("""
from scripts.openbind.profiling import stack_joint_pair as p
print(p.json.dumps(p.extract(p.Path.cwd(),*map(int,p.sys.argv[1:]))))""")
            self.fail(result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(trial.validate(data, JOBS), data)
        self.assertEqual(data["comparison"]["speedup"], 1.25)
        self.assertEqual(data["tiles"]["coverage"]["attention_joint_forward"], 571584)
        self.assertEqual(
            data["tiles"]["coverage"]["multiplication_joint_forward"], 571584
        )
        self.assertEqual(data["tiles"]["coverage"]["attention_joint_backward"], 166400)
        self.assertEqual(
            data["tiles"]["coverage"]["multiplication_stock64_forward"], 87936
        )
        self.assertEqual(data["original"]["coverage"]["custom_hooks"], 0)
        self.assertNotEqual(self.staged(args=JOBS[::-1]).returncode, 0)
        with self.assertRaises(ValueError):
            trial.validate(data, JOBS[::-1])
        data["tiles"]["coverage"]["multiplication_saved_tensors"] = 1
        with self.assertRaises(ValueError):
            trial.validate(data, JOBS)

    def test_control_runs_receiver_directly(self):
        result = self.staged("""from unittest.mock import Mock, patch
from pathlib import Path
from scripts.openbind.profiling import receive_rank, stack_joint_pair_rank as r
with patch.object(r,"role",return_value=(Path.cwd(),2,"original")), \\
     patch.object(r.timing,"install",side_effect=AssertionError) as custom, \\
     patch.object(receive_rank,"run") as receiver:
    r.run(Path("fake"),Mock(),object())
    custom.assert_not_called()
    receiver.assert_called_once()
    assert receiver.call_args.args[1:3]==(2,"candidate-receive")
""")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_reject(self):
        for path, fn in [
            (
                self.attempt / "rank-1/joint-checks.json",
                lambda x: x[0]["proof"]["multiplication"].update(input_tensors=0),
            ),
            (
                self.arms[1][0] / "rank-3/joint-counts.json",
                lambda x: x[1]["proof"].update(attention_joint_backward=0),
            ),
            (
                self.arms[1][0] / "rank-6/joint-counts.json",
                lambda x: x[5]["proof"].update(multiplication_joint_forward=0),
            ),
            (
                self.arms[1][0] / "joint-build.json",
                lambda x: x["attention"].update(pinned=0),
            ),
        ]:
            with self.subTest(path=path), change(path, fn):
                self.assertNotEqual(self.staged().returncode, 0)
        for name in (
            "joint-build.json",
            "tools/prebuild.sh",
            "rank-2/joint-counts.json",
            "joint-seconds.json",
        ):
            path = self.arms[0][0] / name
            with self.subTest(name=name):
                path.symlink_to(self.root / "missing")
                try:
                    self.assertNotEqual(self.staged().returncode, 0)
                finally:
                    path.unlink()
