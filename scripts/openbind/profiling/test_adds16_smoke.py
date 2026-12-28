"""Exercise the private worker, completion gate and archive reader on CPU."""

import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import openbind
from scripts.openbind.profiling import (
    adds16_launch,
    rerun,
    stack16,
    test_stack16,
    verify_adds_control,
    verify_bias_adds,
    verify_pair_grad,
)
from scripts.openbind.profiling import adds16_smoke as smoke
from scripts.openbind.profiling.graph_depth import read
from scripts.openbind.profiling.test_adds16_proof import SUMMARY, rows
from scripts.openbind.profiling.test_graph_depth import replaced, write
from scripts.openbind.profiling.test_stack16_delivery import ArchiveJob

JOB = 10001


class Smoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = cls.stage = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory())
        ).resolve()
        cls.reference = test_stack16.stage_fixture(stage)
        _, _, prior = test_stack16.campaign_fixture(stage, ArchiveJob(9367))
        test_stack16.campaign_fixture(stage, ArchiveJob(9368), prior)

        def before_submit(path, value):
            if path.name == "plan.json":
                smoke.adapt(path.parent, value)
            write(path, value)

        with patch.object(test_stack16, "write", before_submit):
            cls.root, cls.folder, cls.run_dir = test_stack16.campaign_fixture(
                stage, JOB
            )
        for rank in stack16.RANKS:
            write(cls.folder / f"rank-{rank}/adds-checks.json", rows(rank))
        cls.tools = cls.root / "candidate/src" / smoke.TOOLS
        cls.env = dict(
            PAIR_ROOT=str(cls.root),
            STAGE=str(stage),
            ATTEMPT=str(cls.folder),
            MODE="markers",
            RUN_KEY="candidate-smoke",
            SLURM_PROCID="15",
            STOP="205",
            FIRST="202",
            LAST="204",
            DETAIL_RANK="0",
            OF3_TRIANGLE_BACKEND="turbo",
            OF3_TRAIN_SEED="42",
            ARM="turbo",
            TORCHINDUCTOR_COMPILE_THREADS="2",
            RUNTIME="8399",
            PARENT="parent-native-384-8433",
            OF3_PER_NODE="8",
            OF3_NODES="2",
            OF3_AUDIT_RANKS="16",
            SLURM_JOB_NUM_NODES="2",
            SLURM_NTASKS="16",
        )

    def prefix(self):
        return subprocess.run(
            [
                sys.executable,
                "-BS",
                "-m",
                "scripts.openbind.profiling.prefix",
                self.run_dir,
                self.stage / "audit-8432",
                self.reference,
            ],
            cwd=self.root / "candidate/src",
            env=self.env,
            capture_output=True,
            text=True,
        )

    def test_plan_and_prefix(self):
        plan = read(self.root / "plan.json")
        rerun.validate_stack16(smoke.normalized(plan))
        with self.assertRaises(ValueError):
            smoke.adapt(self.root, plan)
        for delta in [
            dict(stack16_adds=1),
            dict(stop=206),
            dict(adds_control_sha256="0" * 64),
            dict(stack16_index=True),
            dict(receiver_loop=True),
        ]:
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                smoke.normalized(plan | delta)
        result = self.prefix()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), read(self.folder / "prefix.json"))

    def test_reader(self):
        result = subprocess.run(
            [
                sys.executable,
                "-BS",
                "-m",
                "scripts.openbind.profiling.adds16_smoke",
                str(JOB),
            ],
            cwd=self.root,
            env=dict(PYTHONPATH="candidate/src"),
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for token in ("private", "sha256", str(self.stage)):
            self.assertNotIn(token, result.stdout)
        info = json.loads(result.stdout)
        self.assertEqual(info, smoke.compare_reference(self.root, JOB))
        self.assertEqual(info["reference_jobs"], [9367, 9368])
        self.assertEqual(info["matched_prefix_heights"], 80)
        self.assertEqual(info["additions"], SUMMARY)
        self.assertNotIn("seconds_per_update", info)
        with self.assertRaises(ValueError):
            smoke.compare_reference(self.root, JOB + 1)
        with (
            replaced(self.run_dir / "runner.yaml", "  seed: 42", "  seed: 43"),
            self.assertRaises(ValueError),
        ):
            smoke.compare_reference(self.root, JOB)

    def test_prefix_rejects_drift(self):
        for path, before, after in (
            (
                self.folder / "rank-15/adds-checks.json",
                '"eligible": 1',
                '"eligible": 0',
            ),
            (
                self.run_dir / "chunk-00015.json",
                '"rng_equal": true',
                '"rng_equal": false',
            ),
            (self.tools / "verify_adds_control.py", "def validate", "def invalid"),
        ):
            with self.subTest(path=path), replaced(path, before, after):
                result = self.prefix()
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(result.stdout)
                with self.assertRaises(ValueError):
                    smoke.compare_reference(self.root, JOB)

    def test_worker_both_checks(self):
        class Metrics:
            on_train_start = on_train_batch_start = Mock()
            on_train_batch_end = on_exception = _flush_ready = Mock()

        modules = {
            name: Mock()
            for name in (
                "torch",
                "torch.utils.data.dataloader",
                "openfold3.core.model.layers",
                "openfold3.core.model.primitives",
                "openfold3.core.utils",
            )
        }
        modules["torch"].cuda.memory_allocated.return_value = 0
        modules["torch"].cuda.memory_reserved.return_value = 0
        out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pairs = read(self.folder / "rank-15/update-checks.json")
        with (
            patch.dict(os.environ, self.env | dict(OUT=str(out)), clear=True),
            patch.dict(sys.modules, modules),
            patch.object(sys, "argv", ["trace_rank.py", "synthetic"]),
            patch.object(
                openbind, "metrics", SimpleNamespace(UpdateMetrics=Metrics), create=True
            ),
            patch.object(openbind, "pilot_rank", Mock(), create=True),
            patch.object(verify_bias_adds, "positions", verify_bias_adds.positions),
            patch.object(verify_adds_control, "install") as install,
            patch.object(verify_pair_grad, "install") as gradients,
        ):
            gradients.return_value.finish_step.side_effect = pairs
            install.return_value.close.side_effect = [
                entry["proof"] for entry in rows(15)
            ]
            trace = runpy.run_path(
                str(self.tools / "trace_rank.py"), run_name="__main__"
            )
            callback = trace["Trace"]()
            trainer = Mock(
                global_rank=15, global_step=200, world_size=16, optimizers=[Mock()]
            )
            model = Mock()
            model.model.named_modules.return_value = []
            with patch.dict(callback.on_train_start.__globals__, instrument=Mock()):
                callback.on_train_start(trainer, model)
            gradients.assert_called_once_with(15)
            for i in range(5):
                callback.on_train_batch_start(trainer, model, None, i)
                install.assert_called_with(model.model, crop=768, rank=15, step=201 + i)
                trainer.global_step += 1
                callback.on_train_batch_end(trainer, model, None, None, i)
            with self.assertRaises(trace["PrefixComplete"]):
                callback.on_train_batch_start(trainer, model, None, 5)
            self.assertEqual(read(out / "adds-checks.json"), rows(15))
            self.assertEqual(read(out / "update-checks.json"), pairs)


class Export(unittest.TestCase):
    def test_schema(self):
        data = adds16_launch.base.reference(JOB) | dict(
            job=JOB,
            reference_jobs=[9367, 9368],
            matched_prefix_heights=80,
            additions=SUMMARY,
        )
        args = [
            sys.executable,
            "-BS",
            "-m",
            adds16_launch.__name__,
            "--validate",
            str(JOB),
        ]
        raw = subprocess.check_output(args, input=json.dumps(data), text=True)
        self.assertEqual(json.loads(raw), data)
        for delta in (
            dict(reference_jobs=[9368, 9367]),
            dict(matched_samples=79),
            dict(job=JOB + 1),
            dict(first_update_seconds=1200.0),
            dict(additions=SUMMARY | dict(eligible=79)),
            dict(peak_allocated_bytes=0),
            dict(extra="unused"),
        ):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                adds16_launch.validate(data | delta, JOB)
