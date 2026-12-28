"""Recheck the triangle timing harness in a fresh two-arm CPU fixture."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import test_stack_joint_pair as stock
from scripts.openbind.profiling import tpf_tri_pair as trial
from scripts.openbind.profiling.test_tpf_tri_route import example
from scripts.openbind.profiling.tpf_tri_prefix import builder

JOBS = (trial.SMOKE + 1, trial.SMOKE + 2)
PREPARE = """
from pathlib import Path
import sys
from scripts.openbind.profiling import rerun, stack_joint_pair as pair
root = Path(sys.argv[1])
probe = sys.argv[2] == "smoke"
plan = rerun.prepare(
    root, "suite", rerun.BASE, 1, candidate="turbo", crop=768,
    candidate_name="stack-compile", experiment="stack-compile",
    turbo_runtime=8399, shared_prefetch=8,
    receiver_pair=not probe, tpf_joint_check=probe
)
if not probe:
    plan.update(nodes=1, per_node=8, train_seed=42)
    pair.adapt(root, plan)
"""


def rows(rank, mode, recycles):
    kind = "joint" if mode == "tiles" else mode
    return [
        dict(rank=rank, step=step, proof=example(r, mode=kind))
        for step, r in enumerate(recycles, 201)
    ]


def stage(cwd, root, mode):
    root.mkdir(parents=True)
    subprocess.run(
        [sys.executable, "-BS", "-c", PREPARE, str(root), mode], cwd=cwd, check=True
    )


def smoke(cwd, stage_dir, build):
    root = stage_dir / "profiling" / trial.UPSTREAM
    stage(cwd, root, "smoke")
    job = trial.SMOKE
    (root / "submission").mkdir()
    (root / "submission/ids").write_text(f"candidate candidate-smoke {job}\n")
    base = root / "candidate"
    run = base / "runs" / f"compare-turbo-768-{job}"
    run.mkdir()
    attempt = base / f"turbo-768-markers.job{job}"
    attempt.mkdir()
    (base / "plan").mkdir()
    (base / "plan/candidate-smoke").write_text(str(attempt))
    (attempt / "id").write_text(str(job))
    (attempt / "run").write_text(str(run))
    (attempt / "partial-verified").touch()
    (attempt / "config").write_text("turbo 768 markers 202 204 205 0")
    stock.write(attempt / "prefix.json", dict(first=201, last=205, ranks=8, matched=40))
    build(attempt)
    for rank in range(8):
        directory = attempt / f"rank-{rank}"
        directory.mkdir()
        stock.write(
            directory / "joint-checks.json", rows(rank, "shadow", (1, 3, 1, 2, 1))
        )
    return attempt


class TrianglePair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        holder = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.tools = trial.stage(holder / "private")
        pins = trial.prefix.pins()
        cls.enterClassContext(patch.object(trial.prefix, "pins", return_value=pins))

        def build(directory):
            stock.write(
                directory / "joint-build.json",
                builder._receipt(pins, dict(input=0, output=0), True),
            )

        class Run(stock.Timing):
            pass

        cls.addClassCleanup(Run.doClassCleanups)

        def prepare(root, **kwargs):
            if kwargs != dict(receiver_pair=True):
                raise ValueError("Expected timing preparation")
            stage(cls.tools.parents[2], root, "timing")
            return stock.pair.read(root / "plan.json")

        with (
            patch.object(stock, "JOBS", JOBS),
            patch.object(stock, "build", build),
            patch.object(stock, "example", rows),
            patch.object(
                stock, "upstream", lambda home: smoke(cls.tools.parents[2], home, build)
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
        )

    postcheck = stock.Timing.postcheck
    test_dry_and_postcheck = stock.Timing.test_dry_and_postcheck

    def test_staged(self):
        result = self.staged()
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(trial.validate(data, JOBS), data)
        self.assertEqual(data["tiles"]["coverage"]["joint_forward"], 571584)
        self.assertEqual(data["original"]["coverage"]["joint_forward"], 0)
        self.assertEqual(data["tiles"]["coverage"]["stock64_forward"], 87936)
        with self.assertRaises(ValueError):
            trial.validate(data, JOBS[::-1])
        data["tiles"]["coverage"]["saved_tensors"] = 1
        with self.assertRaises(ValueError):
            trial.validate(data, JOBS)

    def test_reject(self):
        for path in (
            self.attempt / "rank-0/joint-checks.json",
            self.arms[0][0] / "rank-6/joint-counts.json",
            self.arms[1][0] / "rank-7/joint-counts.json",
        ):
            raw = path.read_bytes()
            try:
                values = json.loads(raw)
                values[-1]["proof"]["backward"] -= 1
                stock.write(path, values)
                self.assertNotEqual(self.staged().returncode, 0)
            finally:
                path.write_bytes(raw)
