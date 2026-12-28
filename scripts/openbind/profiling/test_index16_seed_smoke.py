"""Offline 2×8 seed-43 indexing rehearsal with a synthetic 9695 prefix."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index16_seed_smoke as run
from scripts.openbind.profiling import rerun, test_stack16
from scripts.openbind.profiling import test_stack16_seed_reader as seed
from scripts.openbind.profiling.graph_depth import read
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index16_proof import rows
from scripts.openbind.profiling.test_stack16_seed_pair_reader import receipt

HOSTS = ["worker-0", "worker-1"]
JOB = 9900


class ArchiveJob(int):
    def __format__(self, spec):
        return "if4NAvsu" if spec == "08d" else super().__format__(spec)


def reference(stage):
    test_stack16.stage_fixture(stage)
    root, folder, prior = test_stack16.campaign_fixture(stage, ArchiveJob(9695))
    seed.install(root)
    seed.pilot(stage, folder, prior)
    return folder, prior


def complete(attempt, folder, prior):
    """Supply training outputs only. Keep the launcher's sources and ledger."""
    path = attempt.parent / f"runs/compare-turbo-768-{JOB}"
    shutil.copytree(prior, path)
    config = path / "runner.yaml"
    old = rerun.sha(config)
    seed.rewrite(config, {str(prior): str(path)})
    seed.rewrite(
        path / "inputs.sha256", {str(prior): str(path), old: rerun.sha(config)}
    )
    (attempt / "run").write_text(str(path))
    for name in ("prefix.json", "partial-verified", "job.log"):
        shutil.copyfile(folder / name, attempt / name)
    for rank in range(16):
        target = attempt / f"rank-{rank}"
        shutil.copytree(folder / target.name, target)
        checks = rows(rank)
        for check, chunk in zip(
            checks, read(path / f"chunk-{rank:05d}.json"), strict=True
        ):
            check["indices"] = chunk["height"]
        if rank == 0:
            checks[0].update(helpers=6, reference_splits=6, batch_fallbacks=2)
        write(target / "index-checks.json", checks)
    dispatch = path / "dispatch.json"
    write(dispatch, read(dispatch) | {rerun.INDEX_CALL: 6})
    return path


def stub_transport(tmp, stage):
    tools = tmp / "bin"
    tools.mkdir()
    for name, command in {
        "ssh": '[[ ${@: -2:1} == simulated ]] && exec bash -c "${!#}"',
        "squeue": 'if [[ "$5" == "${PENDING:-}" ]]; then echo 123; fi',
        "sinfo": (
            'if [[ " $* " == *" -n "* ]]; then '
            'if [[ "$7" != "${BUSY:-}" ]]; then echo "$7 h100:8"; fi; '
            "else echo worker-0 h100:8; echo worker-1 h100:8; fi"
        ),
        "sbatch": f'echo "$@" >> "$CALLS"; echo {JOB}',
    }.items():
        path = tools / name
        path.write_text("#!/bin/bash\nset -eu\n" + command + "\n")
        path.chmod(0o700)
    (stage / "pilot.env").write_text('STAGE="$PWD"\n')
    return dict(
        OF3_HOST="simulated",
        OF3_STAGE=str(stage),
        PATH=str(tools) + os.pathsep + os.environ["PATH"],
        HOME=str(tmp),
    )


class SeedSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.stage = cls.tmp / "sim"
        cls.folder, cls.prior = reference(cls.stage)
        cls.env = stub_transport(cls.tmp, cls.stage)
        report = receipt(cls.stage)
        # Match the synthetic narrow input hash only in this disposable copy.
        with patch.dict(seed.seed.REFERENCES, {8502: report["audit384_sha256"]}):
            cls.tools = run.stage(cls.tmp / "synthetic", report)

    def setUp(self):
        self.calls = self.tmp / self.id()

    def invoke(self, *options, tools=None, **env):
        tools = tools or self.tools
        return subprocess.run(
            [*run.command(tools, HOSTS), *options],
            env=dict(self.env, CALLS=str(self.calls), **env),
            capture_output=True,
            text=True,
            cwd=tools.parents[2],
        )

    def test_pinned_dry_plan(self):
        result = self.invoke(tools=run.stage(self.tmp / "production"))
        self.assertEqual(result.returncode, 0, result.stderr)
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        run.verify(plan)
        for edits in (dict(train_seed=42), dict(launcher_sha256="0" * 64)):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                run.verify(plan | edits)
        self.assertFalse(self.calls.exists())

    def test_guards(self):
        for env in (dict(BUSY=HOSTS[0]), dict(PENDING=HOSTS[1])):
            with self.subTest(env=env):
                result = self.invoke("--submit", **env)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Placement unavailable", result.stderr)
        marker = self.folder / "partial-verified"
        moved = marker.rename(self.folder / "unchecked")
        try:
            self.assertNotEqual(self.invoke("--submit").returncode, 0)
        finally:
            moved.rename(marker)
        self.assertFalse(self.calls.exists())

    def check_worker_prefix(self, attempt, path):
        root = attempt.parents[1]
        result = subprocess.run(
            [
                sys.executable,
                "-BS",
                attempt / "tools/prefix.py",
                path,
                self.stage / "audit-9673",
                self.stage / seed.adapter.REFERENCE,
            ],
            cwd=root,
            env=dict(
                PYTHONPATH="candidate/src",
                PAIR_ROOT=str(root),
                STAGE=str(self.stage),
                ATTEMPT=str(attempt),
                RUN_KEY="candidate-smoke",
                MODE="markers",
                STOP="205",
                ARM="turbo",
                OF3_TRIANGLE_BACKEND="turbo",
                OF3_TRAIN_SEED="43",
                TORCHINDUCTOR_COMPILE_THREADS="2",
                RUNTIME="8399",
                PARENT="parent-native-384-8529",
                OF3_PER_NODE="8",
                OF3_NODES="2",
                OF3_AUDIT_RANKS="16",
                SLURM_JOB_NUM_NODES="2",
                SLURM_NTASKS="16",
            ),
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), read(attempt / "prefix.json"))

    def test_submit_and_readback(self):
        result = self.invoke("--check")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.calls.exists())
        result = self.invoke("--submit")
        self.assertEqual(result.returncode, 0, result.stderr)
        (line,) = self.calls.read_text().splitlines()
        for flag in (
            "-t 00:20:00",
            "-N2 -n16 --ntasks-per-node=8",
            "-w worker-0,worker-1",
            "prof-turbo-768-markers",
            "compare turbo 768 parent-native-384-8529 high",
        ):
            self.assertIn(flag, line)
        attempt = Path(line.split()[-6]).parent
        root = attempt.parents[1]
        plan = read(root / "plan.json")
        self.assertEqual(plan["jobs"], [["candidate", "candidate-smoke", "markers"]])
        self.assertEqual(
            [plan[k] for k in ("train_seed", "parent_job", "audit_job", "stop")],
            [43, 8529, 9673, 205],
        )
        path = complete(attempt, self.folder, self.prior)
        self.check_worker_prefix(attempt, path)
        script = root / "candidate/src" / seed.TOOLS / "index16_smoke.py"

        def extract():
            return subprocess.run(
                [sys.executable, "-BS", "-", str(JOB)],
                cwd=root,
                env={"PYTHONPATH": "candidate/src"},
                input=script.read_text(),
                text=True,
                capture_output=True,
            )

        result = extract()
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        for key, value in dict(
            job=JOB,
            train_seed=43,
            audit_job=9673,
            schedule_job=9130,
            parent_job=8529,
            reference_jobs=[9695],
            matched_prefix_heights=80,
            matched_samples=80,
            chunk_checks=80,
            compiled_calls=2560,
            backward_checks=12480,
            first_calls=6,
        ).items():
            self.assertEqual(data[key], value, key)
        self.assertEqual(data["index"]["helpers"], 322)
        self.assertEqual(data["first_calls"], data["per_rank"][0][0]["helpers"])
        for private in (str(self.stage), "private", "example", "seconds_per_update"):
            self.assertNotIn(private, result.stdout)
        for target, old, new in (
            (path / "chunk-00015.json", '"height": 15615', '"height": 15616'),
            (attempt / "rank-15/index-checks.json", '"rng_equal": 1', '"rng_equal": 0'),
            (
                attempt / "rank-15/index-checks.json",
                '"indices": 15615',
                '"indices": 15616',
            ),
            (
                self.prior / "dispatch.json",
                '"turbo_trimul": 600',
                '"turbo_trimul": 360',
            ),
            # Step 400 is outside both five-step prefixes.
            (
                self.stage / "audit-9673/rank-00015.jsonl",
                '"height": 16200',
                '"height": 16201',
            ),
        ):
            with self.subTest(file=target.name), replaced(target, old, new):
                result = extract()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertNotIn(str(self.stage), result.stderr)
