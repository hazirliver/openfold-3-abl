"""Check both staged jobs locally with isolated imports and generated clocks."""

import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import compare_runs, rerun, zip_suffix
from scripts.openbind.profiling import zip_phase_prepare as phase
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_observations import sample
from scripts.openbind.profiling.test_queue_thread import record
from scripts.openbind.profiling.test_zip_gc_clean import sample as counts
from scripts.openbind.profiling.test_zip_index import arm
from scripts.openbind.profiling.test_zip_phase_clock import example
from scripts.openbind.profiling.test_zip_suffix import calls, marker


def exercise_entry():
    """Drive the private rank module without importing the trainer or CUDA."""
    import os
    from contextlib import contextmanager
    from pathlib import Path
    from unittest.mock import patch

    from scripts.openbind.profiling import zip_suffix_gc_rank as entry
    from scripts.openbind.profiling import zip_worker

    campaign = Path(os.environ["C"])
    attempt = Path((campaign / "plan/clean-1").read_text())
    metrics, pilot = object(), object()
    calls = []

    @contextmanager
    def observe(*args):
        assert args == (metrics, 3, attempt / "rank-3")
        calls.append("inside")
        yield
        calls.append("outside")

    def measure(path, rank, directory, **kwargs):
        assert zip_worker._config(path) == (attempt, "candidate", 3)
        assert kwargs == dict(scheduled=True, metrics=metrics, pilot=pilot)
        assert rank == 3 and directory == attempt / "rank-3"
        calls.append("measure")

    with (
        patch.object(zip_worker, "_config", return_value=(attempt, campaign.name, 3)),
        patch.object(entry.zip_phase_clock, "observe", observe),
        patch.object(entry.zip_gc_clean_rank, "measure", measure),
    ):
        entry.run(campaign / "runner.yaml", pilot, zip_worker, metrics)
    assert calls == ["inside", "measure", "outside"]


def fake_arm(root, side, job, dry):
    attempt, run, obs = arm(root, side, job, 1)
    shutil.copytree(dry / "tools", attempt / "tools")
    shutil.copyfile(dry / "job", attempt / "job")
    write(run / "dispatch.json", calls(side))
    if side == "candidate":
        with (attempt / "job.log").open("a") as log:
            log.writelines(map(marker, range(8)))
    for rank in range(8):
        folder = attempt / f"rank-{rank}"
        folder.mkdir()
        row = record(rank, 200)
        row["deliveries"]["prefetch"] = 12
        write(folder / "receiver.json", row)
        write(folder / "resource-check.json", row["resources"])
        write(folder / "gc-counts.json", counts(rank, True))
        write(folder / "phase-clock.json", example(rank))
        gpu = obs / f"gpu-{rank:05d}.json"
        sensor = phase.graph.read(gpu)
        sensor["bounds"] = [[i, float(t)] for i, t in sensor["bounds"]]
        rows = sensor["samples"] = []
        for i in range(10, 2031):
            reading = dict(sample(i / 10), limit_w=700, mj=i * 64000, watts=640)
            if rank:
                for k in ("ticks", "idle", "read", "write", "ram_gib"):
                    del reading[k]
            rows.append(reading)
        write(gpu, sensor)
    return attempt, run


class PhaseDiagnostic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        (stage / "env").mkdir()
        (stage / "env/runtime-8399.sha256").write_text("d" * 64)
        (stage / "pilot.sha256").write_text("private")
        parent = stage / "runs/parent-cueq-384-8051"
        parent.mkdir(parents=True)
        write(
            parent / "verified.json",
            dict(global_step=200, next_epoch=1, sha256="a" * 64),
        )
        root = cls.root = stage / "profiling/private"
        root.mkdir(parents=True)
        plan = rerun.prepare(
            root,
            "S01",
            rerun.BASE,
            1,
            turbo_runtime=8399,
            zip_wide_12=True,
            zip_suffix_pair=True,
            zip_suffix_receiver=True,
            zip_suffix_gc=True,
        )
        plan.update(nodes=1, per_node=8, train_seed=42)
        cls.clean = json.loads(json.dumps(plan))
        cls.plan = phase.adapt(root, plan)
        dry = stage / "dry"
        shutil.copytree(root, dry, copy_function=os.link)
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=dry, capture_output=True, check=True
        )
        cls.commands = (dry / "submission/commands").read_text().splitlines()
        cls.arms = {}
        (root / "submission").mkdir()
        with (root / "submission/ids").open("w") as ledger:
            for job, side in enumerate(zip_suffix.SIDES, 95001):
                print(side, "clean-1", job, file=ledger)
                cls.arms[side] = fake_arm(
                    root, side, job, compare_runs.attempt(dry, side, "clean-1")
                )

    def execute(self, side=None, *, clean=False):
        if side is None:
            src = self.root / "candidate/src" / phase.TOOLS
            code = ((rerun.HERE if clean else src) / "zip_suffix.py").read_text()
            args = ["-", "95001", "95002"]
        else:
            attempt, run = self.arms[side]
            code = None
            args = [
                "-m",
                "scripts.openbind.profiling.zip_suffix",
                run,
                attempt,
                "clean-1",
            ]
        return subprocess.run(
            [sys.executable, "-BS", *args],
            cwd=self.root,
            input=code,
            text=True,
            env=dict(os.environ, PYTHONPATH=f"{side or 'candidate'}/src"),
            capture_output=True,
        )

    def test_cli_and_dependencies(self):
        cmd = [
            sys.executable,
            "-BS",
            rerun.HERE / "rerun.py",
            "S01",
            "--pairs",
            "1",
            "--zip-wide-12",
            "--zip-suffix-pair",
            "--zip-suffix-receiver",
            "--node",
            "worker-4",
            "--zip-suffix-phases",
        ]
        result = subprocess.run(
            [*cmd, "--zip-suffix-gc"], text=True, capture_output=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.JSONDecoder().raw_decode(result.stdout)[0], self.plan)
        for extra in ([], ["--zip-suffix-gc", "--suffix-first"]):
            result = subprocess.run([*cmd, *extra], capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(b"--zip-suffix-phases requires", result.stderr)
        control, trial = self.commands
        self.assertNotIn("--dependency", control)
        self.assertIn("--dependency=afterok:100", trial)
        for command in self.commands:
            self.assertIn("-N1 -n8 --ntasks-per-node=8", command)
            self.assertIn("-t 00:45:00", command)

    def test_only_private_schedule(self):
        self.assertTrue(self.plan["zip_suffix_phases"])
        self.assertEqual(self.plan["zip_phase_sha256"], phase.PINS)
        self.assertEqual(self.plan["changes"], self.clean["changes"])
        with self.assertRaises(ValueError):
            zip_suffix.validate_plan(self.plan, receiver=True)
        for bad in (
            self.clean,
            self.plan | {"zip_suffix_phases": 1},
            self.plan | {"zip_phase_sha256": {}},
            self.plan | {"suffix_gc_sha256": rerun.ZIP_SUFFIX_GC_RANK_SHA256},
            self.plan | {"suffix_first": True, "jobs": zip_suffix.JOBS[::-1]},
        ):
            with self.assertRaises(ValueError):
                phase.project(bad)
        for name, digest in phase.ORIGINAL.items():
            self.assertEqual(rerun.sha(rerun.HERE / name), digest)
        for side, (attempt, _) in self.arms.items():
            tools = self.root / side / "src" / phase.TOOLS
            phase.check_files(tools)
            phase.check_files(attempt / "tools")
            script = (attempt / "job").read_text()
            self.assertLess(
                script.index("profiling.zip_suffix "),
                script.index('touch "$ATTEMPT/verified"'),
            )
            self.assertEqual(
                (tools / "monitor.py").read_text(),
                (rerun.HERE / "monitor.py")
                .read_text()
                .replace("PERIOD = 2.0", "PERIOD = 0.1"),
            )
            with (
                replaced(tools / phase.RANK, "observe(", "ignore("),
                self.assertRaises(ValueError),
            ):
                phase.check_files(tools)

    def test_worker_and_stdin(self):
        for side in (*zip_suffix.SIDES, None):
            result = self.execute(side)
            self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads(result.stdout)
        self.assertIs(row["zip_suffix_phases"], True)
        self.assertIs(row["suffix_gc"], True)
        self.assertIs(row["suffix_receiver_384"], True)
        self.assertEqual(row["matched_samples"], 1600)
        for side in zip_suffix.SIDES:
            hw = row[side]["hardware"]
            self.assertEqual(hw["samples"], 8 * 1800)
            self.assertEqual(hw["intervals"], 8 * 1799)
            self.assertAlmostEqual(hw["timed"]["joules"], 8 * 180 * 640)
        self.assertNotIn("start_ns", result.stdout)
        self.assertNotIn("private", result.stdout)
        self.assertNotEqual(self.execute(clean=True).returncode, 0)

    def test_clock_wraps_existing_schedule(self):
        for side in self.arms:
            result = subprocess.run(
                [sys.executable, "-BS", "-"],
                input=inspect.getsource(exercise_entry) + "\nexercise_entry()\n",
                text=True,
                cwd=self.root,
                env=dict(
                    os.environ,
                    PAIR_ROOT=str(self.root),
                    C=str(self.root / side),
                    RUN_KEY="clean-1",
                    OF3_OBSERVE=str(self.root / f"observations/{side}-clean-1"),
                    PYTHONPATH=f"{side}/src",
                ),
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_bad_receipts(self):
        attempt, _ = self.arms["baseline"]
        folder = self.root / "observations/baseline-clean-1"
        for path, old, new in (
            (attempt / "job", phase.RANK, "zip_suffix_rank.py"),
            (attempt / "rank-7/phase-clock.json", '"ema"', '"other"'),
            (attempt / "tools/monitor.py", "PERIOD = 0.1", "PERIOD = 2.0"),
            (folder / "gpu-00000.json", '"ticks"', '"missing"'),
        ):
            with self.subTest(file=path.name), replaced(path, old, new):
                self.assertNotEqual(self.execute("baseline").returncode, 0)
        path = folder / "gpu-00001.json"
        sensor = phase.graph.read(path)
        with replaced(
            path, json.dumps(sensor["samples"]), json.dumps(sensor["samples"][::20])
        ):
            self.assertNotEqual(self.execute("baseline").returncode, 0)
