"""Offline reversed indexing pair with synthetic seed-43 audits and prefixes."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import index16_pair as pair
from scripts.openbind.profiling import index16_seed_pair as run
from scripts.openbind.profiling import rerun, test_stack16, verify_index_batch
from scripts.openbind.profiling import test_index16_seed_smoke as fixture
from scripts.openbind.profiling import test_stack16_seed_reader as seed
from scripts.openbind.profiling.graph_depth import read
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_index16_pair import arm
from scripts.openbind.profiling.test_stack16_seed_pair_reader import receipt, update

JOBS = (9902, 9901)  # Reader arguments are always control, indexed.
INDEX = "profiling/repeat-XwPclcp9/candidate/runs/compare-turbo-768-9891"
COUNTERS = dict(first_index_groups=3, first_index_splits=6, first_index_completed=1)


def invoke(module, tools, env, *opts):
    return subprocess.run(
        [*module.command(tools, fixture.HOSTS), *opts],
        cwd=tools.parents[2],
        env=env,
        text=True,
        capture_output=True,
    )


def references(tmp, stage):
    """Generate the real 9891 launcher and receipts under the archived name."""
    test_stack16.stage_fixture(stage)
    root, folder, plain = test_stack16.campaign_fixture(stage, fixture.ArchiveJob(9695))
    seed.install(root)
    _, ref, control = test_stack16.campaign_fixture(stage, 9753, plain)
    update(ref, control, prefix=False)
    seed.pilot(stage, folder, plain)
    report = receipt(stage)
    with patch.dict(seed.seed.REFERENCES, {8502: report["audit384_sha256"]}):
        prefix = fixture.run.stage(tmp / "prefix", report)
        tools = run.stage(tmp / "timing", report, helpers=6)
    calls = tmp / "prefix-calls"
    with patch.object(fixture, "JOB", 9891):
        env = fixture.stub_transport(tmp, stage)
        result = invoke(fixture.run, prefix, dict(env, CALLS=str(calls)), "--submit")
        if result.returncode:
            raise AssertionError(result.stderr)
        original = Path(calls.read_text().split()[-6]).parents[2]
        archive = original.rename((stage / INDEX).parents[2])
        seed.rewrite(
            archive / "candidate/plan/candidate-smoke", {str(original): str(archive)}
        )
        attempt = pair.compare_runs.attempt(archive, "candidate", "candidate-smoke")
        fixture.complete(attempt, folder, plain)
    # Only the fully batched first draw qualifies for timing.
    path = attempt / "rank-0/index-checks.json"
    checks = read(path)
    checks[0].update(
        batch_calls=3, batch_groups=6, batch_fallbacks=0, fallbacks=0, fallback_groups=0
    )
    write(path, checks)
    (tmp / "bin/sbatch").write_text(
        '#!/bin/bash\nset -eu\necho "$@" >> "$CALLS"\n'
        'echo "$((9900+$(wc -l < "$CALLS")))"\n'
    )
    return tools, env, attempt, control


def complete(root, control):
    arms = []
    for key, job in zip(pair.KEYS, JOBS, strict=True):
        folder, path = arm(root, control, key, job)
        (folder / "node").write_text(",".join(fixture.HOSTS))
        target = path / "dispatch.json"
        calls = read(target) | COUNTERS
        if key == pair.KEYS[1]:
            calls.update({rerun.INDEX_CALL: 6, "_checked_index_batch": 3})
        write(target, calls)
        arms.append((folder, path))
    # The staged reader must derive the 200-step inputs from the CPU audit.
    shutil.rmtree(control.parents[2])
    return arms


class SeedPair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.stage = cls.tmp / "sim"
        cls.tools, cls.env, cls.prefix, control = references(cls.tmp, cls.stage)
        calls = cls.tmp / "calls"
        env = dict(cls.env, CALLS=str(calls))
        result = invoke(run, cls.tools, env, "--check")
        if result.returncode or calls.exists():
            raise AssertionError(result.stderr)
        result = invoke(run, cls.tools, env, "--submit")
        if result.returncode:
            raise AssertionError(result.stderr)
        cls.lines = calls.read_text().splitlines()
        cls.root = Path(cls.lines[0].split()[-6]).parents[2]
        cls.arms = complete(cls.root, control)

    def extract(self, jobs=JOBS):
        script = self.root / "candidate/src" / pair.TOOLS / "index16_pair.py"
        return subprocess.run(
            [sys.executable, "-BS", "-", *map(str, jobs)],
            cwd=self.root,
            env={"PYTHONPATH": "candidate/src"},
            input=script.read_text(),
            text=True,
            capture_output=True,
        )

    def test_dry_plan(self):
        tools = run.stage(self.tmp / "production")
        result = invoke(run, tools, self.env)
        self.assertEqual(result.returncode, 0, result.stderr)
        plan, _ = json.JSONDecoder().raw_decode(result.stdout)
        run.verify(plan)
        for edits in (dict(jobs=plan["jobs"][::-1]), dict(train_seed=42)):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                run.verify(plan | edits)

    def test_guards(self):
        calls = self.tmp / "rejected"
        env = dict(self.env, CALLS=str(calls))
        for busy in (dict(BUSY="worker-1"), dict(PENDING="worker-0")):
            with self.subTest(busy=busy):
                result = invoke(run, self.tools, env | busy, "--submit")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Placement unavailable", result.stderr)
        marker = self.prefix / "partial-verified"
        missing = marker.rename(self.prefix / "unfinished")
        try:
            self.assertNotEqual(invoke(run, self.tools, env, "--submit").returncode, 0)
        finally:
            missing.rename(marker)
        self.assertFalse(calls.exists())

    def test_submission(self):
        plan = read(self.root / "plan.json")
        self.assertEqual(plan["index_smoke_reference"], INDEX)
        self.assertEqual(plan["stack16_smoke_reference"], fixture.run.REFERENCE)
        self.assertEqual(
            (self.root / "submission/ids").read_text().splitlines(),
            [
                "candidate candidate-scale-indexed 9901",
                "baseline candidate-scale-control 9902",
            ],
        )
        for i, (line, side) in enumerate(
            zip(self.lines, ("candidate", "baseline"), strict=True)
        ):
            for flag in (
                "-t 01:15:00",
                "-N2 -n16 --ntasks-per-node=8",
                "-w worker-0,worker-1",
                "prof-turbo-768-off",
                "compare turbo 768 parent-native-384-8529 high",
            ):
                self.assertIn(flag, line)
            self.assertEqual("afterok:9901" in line, bool(i))
            self.assertEqual("--kill-on-invalid-dep=yes" in line, bool(i))
            job = Path(line.split()[-6])
            self.assertEqual(job.parents[1], self.root / side)
            script = job.read_text()
            self.assertEqual(script.count(f"exec python {pair.TOOLS}/{pair.ENTRY}"), 1)
            self.assertEqual(script.count(f"python -m {pair.__name__} "), 1)
            subprocess.run(["bash", "-n", job], check=True)

    def test_reader(self):
        result = self.extract()
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        for key, expected in dict(
            train_seed=43,
            smoke_job=9695,
            index_smoke_job=9891,
            parent_job=8529,
            audit384_job=8502,
            audit_job=9673,
            schedule_job=9130,
            matched_prefix_heights=80,
            matched_chunk_heights=3200,
            matched_samples=3200,
            compiled_calls_per_arm=102400,
            same_pair_placement=True,
        ).items():
            self.assertEqual(data[key], expected, key)
        self.assertNotIn("reference_job", data)
        self.assertEqual(data["comparison"]["matched_replay_ranks"], 16)
        self.assertEqual(data["comparison"]["throughput_pct"], 0)
        for i, name in enumerate(("control", "indexed")):
            row = data[name]
            self.assertEqual((row["job"], row["first_index_calls"]), (JOBS[i], i * 6))
            self.assertEqual(row["first_batch_checks"], i * 3)
            for key, value in COUNTERS.items():
                self.assertEqual(row[key], value, key)
            self.assertEqual(row["receiver"]["timed"]["deliveries"], 2880)
            self.assertEqual(row["preclip"]["count"], 3200)
        for private in (str(self.stage), "example", "worker-0", "sha256"):
            self.assertNotIn(private, result.stdout)
        self.assertNotEqual(self.extract(JOBS[::-1]).returncode, 0)

    def test_worker_completion(self):
        # The indexed job can complete before the control has any outputs.
        for i in (1, 0):
            attempt = self.arms[i][0]
            marker = attempt / "verified"
            marker.unlink()
            control = self.arms[0][1]
            if i:
                control.rename(control.with_name("not-started"))
            try:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-BS",
                        "-m",
                        pair.__name__,
                        self.root,
                        attempt,
                        pair.KEYS[i],
                    ],
                    cwd=self.root,
                    env={"PYTHONPATH": f"{pair.SIDES[i]}/src"},
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse(result.stdout)
                self.assertNotEqual(self.extract().returncode, 0)
            finally:
                if i:
                    control.with_name("not-started").rename(control)
                marker.touch()

    def test_reject_smoke_fallback(self):
        path = self.prefix / "rank-0/index-checks.json"
        checks = read(path)
        first = json.dumps(checks[0])
        checks[0].update(
            batch_calls=2,
            batch_groups=5,
            batch_fallbacks=1,
            fallbacks=1,
            fallback_groups=2,
        )
        # A valid correctness receipt can describe a route ineligible for timing.
        verify_index_batch.validate(checks, 0)
        with replaced(path, first, json.dumps(checks[0])):
            result = self.extract()
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")

    def test_reject_drift(self):
        (baseline, a), (candidate, b) = self.arms
        for path, old, new in (
            (self.root / "submission/ids", "indexed 9901", "indexed 9902"),
            (
                a / "dispatch.json",
                '"first_index_completed": 1',
                '"first_index_completed": true',
            ),
            (a / "dispatch.json", '"first_index_splits": 6', '"first_index_splits": 4'),
            (a / "dispatch.json", "{", f'{{"{rerun.INDEX_CALL}": 6,'),
            (
                b / "dispatch.json",
                '"_checked_index_batch": 3',
                '"_checked_index_batch": 2',
            ),
            (b / "dispatch.json", '"first_index_groups": 3', '"first_index_groups": 4'),
            (
                b / "dispatch.json",
                f'"{rerun.INDEX_CALL}": 6',
                f'"{rerun.INDEX_CALL}": 8',
            ),
            (
                self.prefix / "rank-15/index-checks.json",
                '"rng_equal": 1',
                '"rng_equal": 0',
            ),
            (baseline / "rank-15/receiver.json", '"ordinal": 200', '"ordinal": 199'),
            (candidate / "node", "worker-0,worker-1", "worker-1,worker-0"),
            (b / "replay/epoch-00002/rank-00015.pt", "replay 15", "replay 7"),
            (a / "chunk-00015.json", '"height": 16200', '"height": 16201'),
            (
                self.stage / "audit-9673/rank-00015.jsonl",
                '"height": 16200',
                '"height": 16201',
            ),
        ):
            with self.subTest(file=path.name, field=old), replaced(path, old, new):
                result = self.extract()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertNotIn(str(self.stage), result.stderr)
