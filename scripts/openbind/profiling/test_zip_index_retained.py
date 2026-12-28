"""Rehearse both retained backends, scheduled receipts and the paired reader."""

import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import test_zip_reuse_pair as fixturelib
from scripts.openbind.profiling import zip_index_retained as testbed
from scripts.openbind.profiling import zip_index_retained_launch as launch
from scripts.openbind.profiling import zip_suffix
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_queue_thread import record
from scripts.openbind.profiling.test_zip_gc_clean import sample
from scripts.openbind.profiling.test_zip_index import arm
from scripts.openbind.profiling.test_zip_suffix import calls, marker


def exercise():
    """Inside the staged tree exercise the actual hook, with CPU function stand-ins."""
    import os
    import sys
    import tempfile
    from contextlib import ExitStack
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import patch

    sys.modules["pytorch_lightning"] = SimpleNamespace(Callback=object)
    from scripts.openbind import dispatch
    from scripts.openbind.profiling import zip_suffix as reader
    from scripts.openbind.profiling import zip_suffix_gc_rank as entry
    from scripts.openbind.profiling import zip_worker

    base = Path(os.environ["C"])
    trial = base.name == "candidate"
    key = reader.rerun.INDEX_CALL
    module, split = key.split(":")
    source = SimpleNamespace(__file__=base / "src" / reader.SOURCE)
    sys.modules[module] = source
    dispatch_class = dispatch.DispatchCounts
    if trial:

        def identity(x):
            return x

        setattr(source, split, identity)
        source._checked_index_batch = identity

    def start(self, trainer, pl_module):
        self.stack, self.expected, self.compiled = ExitStack(), [], False

    def measure(path, rank, directory, **kwargs):
        assert kwargs["scheduled"] is True
        assert zip_worker._config(path) == (attempt, "candidate", 0)
        trainer = SimpleNamespace(
            is_global_zero=True,
            global_step=200,
            world_size=8,
            global_rank=rank,
            local_rank=rank,
        )
        counter = dispatch.DispatchCounts(attempt)
        counter.on_train_start(trainer, None)
        if trial:
            for _ in range(4):
                assert getattr(source, split)(1) == getattr(source, split)(1)
                assert source._checked_index_batch(accept)
        counter.on_train_batch_end(trainer, None, None, None, 0)
        if trial:
            assert getattr(source, split) is source._checked_index_batch is identity
        expected = {key: 8, "_checked_index_batch": 4} if trial else {}
        assert reader.graph.read(attempt / "dispatch.json") == expected

    for accept in [True, False] if trial else [True]:
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            attempt = Path(tmp)
            with (
                patch.object(
                    zip_worker, "_config", return_value=(attempt, base.name, 0)
                ),
                patch.object(entry.zip_gc_clean_rank, "measure", measure),
                patch.object(dispatch_class, "on_train_start", start),
            ):
                try:
                    entry.run(base / "runner.yaml", object(), zip_worker, object())
                except ValueError as exc:
                    assert not accept and "First draw used fallback" in str(exc)
                else:
                    assert accept
            assert dispatch.DispatchCounts is dispatch_class


class Retained(unittest.TestCase):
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
        cls.plan = testbed.prepare(root)
        dry = stage / "dry"
        shutil.copytree(root, dry, copy_function=os.link)
        subprocess.run(
            ["bash", "run_pair.sh", "dry"], cwd=dry, capture_output=True, check=True
        )
        cls.commands = (dry / "submission/commands").read_text().splitlines()
        (root / "submission").mkdir()
        cls.jobs = dict(baseline=95001, candidate=95002)
        cls.arms = {}
        with (root / "submission/ids").open("w") as ledger:
            for side, job in cls.jobs.items():
                print(side, "clean-1", job, file=ledger)
                trial = side == "candidate"
                attempt, run, obs = arm(root, side, job, 4 if trial else 5)
                cls.arms[side] = attempt, run, obs
                with (attempt / "job.log").open("a") as log:
                    log.writelines(marker(r) for r in range(8))
                raw = calls("candidate")
                if trial:
                    raw.update({testbed.rerun.INDEX_CALL: 8, "_checked_index_batch": 4})
                write(run / "dispatch.json", raw)
                for rank in range(8):
                    directory = attempt / f"rank-{rank}"
                    directory.mkdir()
                    rec = record(rank, 200)
                    rec["deliveries"]["prefetch"] = 12
                    write(directory / "receiver.json", rec)
                    write(directory / "resource-check.json", rec["resources"])
                    write(directory / "gc-counts.json", sample(rank, True))

    def test_isolation(self):
        plan = self.plan
        self.assertEqual(plan["changes"], {testbed.SOURCE: testbed.FILES})
        self.assertEqual(plan["manifests"]["baseline/core"], zip_suffix.CORE)
        self.assertEqual(plan["manifests"]["candidate/core"], testbed.CORE)
        first, second = self.commands
        self.assertNotIn("--dependency", first)
        self.assertIn("--dependency=afterok:100", second)
        for command in self.commands:
            self.assertIn("-N1 -n8 --ntasks-per-node=8", command)
            self.assertIn("-t 00:45:00", command)
        with self.assertRaises(ValueError):
            testbed.adapt(self.root, plan)
        self.assertNotEqual(
            fixturelib.ReusePairTests.execute(
                self.root, self.jobs, legacy=True
            ).returncode,
            0,
        )

    def test_dry_driver(self):
        proc = subprocess.run(
            [sys.executable, "-BS", "-m", launch.__name__, "worker-1"],
            cwd=testbed.rerun.ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        plan, end = json.JSONDecoder().raw_decode(proc.stdout)
        self.assertEqual(plan, self.plan)
        self.assertIn("No upload or job submission.", proc.stdout[end:])
        with (
            patch.object(launch, "PROOF", (9157, launch.PROOF[1])),
            self.assertRaises(ValueError),
        ):
            launch.qualify()
        with patch.object(launch.rerun, "main") as runner:
            for worker in ("auto", "worker-11", "worker-2,worker-3"):
                with self.assertRaises(ValueError):
                    launch.launch(worker, "check")
            runner.assert_not_called()

    def test_callbacks(self):
        for side in self.jobs:
            proc = subprocess.run(
                [sys.executable, "-BS", "-"],
                cwd=self.root,
                text=True,
                input=inspect.getsource(exercise) + "\nexercise()\n",
                capture_output=True,
                env=dict(
                    os.environ,
                    PYTHONPATH=f"{side}/src",
                    C=str(self.root / side),
                    PAIR_ROOT=str(self.root),
                    RUN_KEY="clean-1",
                    OF3_OBSERVE=str(self.root / f"observations/{side}-clean-1"),
                ),
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_export(self):
        for side, fixture in self.arms.items():
            proc = fixturelib.ReusePairTests.execute(
                self.root, self.jobs, side, check=fixture
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
        proc = fixturelib.ReusePairTests.execute(self.root, self.jobs)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["retained_index_384"])
        self.assertEqual(data["matched_samples"], 1600)
        for side in self.jobs:
            row = data[side]
            self.assertEqual(row["retained_blocks"], 16)
            self.assertEqual(row["first_batch_attention"], 418)
            self.assertEqual(row["gen2"]["explicit"], 128)
            self.assertEqual(row["first_batch_checks"], 4 if side == "candidate" else 0)

    def test_reject_changes(self):
        a, b = self.arms["baseline"], self.arms["candidate"]
        for path, before, after in (
            (a[0] / "job.log", "retained=16", "retained=0"),
            (b[1] / "dispatch.json", "_checked_index_batch", "other"),
            (a[1] / "dispatch.json", "_attention", "_checked_index_batch"),
            (self.root / "plan.json", zip_suffix.CORE, testbed.CORE),
            (self.root / "candidate.patch", "index", "altered"),
        ):
            with self.subTest(before=before), replaced(path, before, after):
                self.assertNotEqual(
                    fixturelib.ReusePairTests.execute(self.root, self.jobs).returncode,
                    0,
                )
