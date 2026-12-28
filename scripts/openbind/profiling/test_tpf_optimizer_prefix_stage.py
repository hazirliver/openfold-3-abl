"""CPU-only checks for the combined single-worker shadow prefix."""

import importlib.util
import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import openbind
from scripts.openbind import profiling
from scripts.openbind.profiling import index_adds_smoke_probe as fusion
from scripts.openbind.profiling import tpf_optimizer_prefix_stage as stage
from scripts.openbind.profiling import verify_adds_control


def module(folder, name):
    spec = importlib.util.spec_from_file_location(
        "scripts.openbind.profiling._" + name, folder / (name + ".py")
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Combined(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        (cls.root / "candidate").mkdir()
        cls.folder = stage.stage(cls.root / "candidate/src")
        cls.runner = module(cls.folder, "rerun")
        cls.plan = stage.dry(cls.folder, "worker-6")
        (cls.root / "plan.json").write_text(json.dumps(cls.plan))

    def test_dry(self):
        args = stage.command(self.folder, "worker-6")
        self.assertFalse({"--check", "--submit", "--tpf-joint-check"} & set(args))
        self.assertIn("--stack-index-check", args)
        self.assertEqual(self.plan["manifests"]["candidate/helpers"], stage.HELPERS)
        with self.assertRaises(ValueError):
            stage.verify_plan(self.plan | {"train_seed": 43})
        self.assertFalse((self.folder / "tpf_joint_timing.py").exists())
        for node in ("worker-11", "worker-2 --submit", ""):
            with self.assertRaises(ValueError):
                stage.command(self.folder, node)
        for check in (
            self.runner.validate_stack_index,
            self.runner.validate_stack_loop,
            self.runner.validate_adds,
            self.runner.validate_tpf_joint,
        ):
            check(self.plan)
            for field in ("stack_loop", "adds_fast_sha256", "tpf_joint_text", "stop"):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    check(self.plan | {field: None})
        manifests = dict.fromkeys(("candidate/helpers", "baseline/helpers"), "0" * 64)
        with self.assertRaises(ValueError):
            stage.verify_plan(
                self.plan | {"manifests": self.plan["manifests"] | manifests}
            )

    def test_shadow_guard(self):
        path = self.folder / "tpf_concurrent_payload.py"
        old = path.read_bytes()
        try:
            path.write_bytes(old + b"\n")
            with self.assertRaises(ValueError):
                self.runner.validate_tpf_joint(self.plan)
        finally:
            path.write_bytes(old)

    def test_receipt_sets(self):
        check = module(self.folder, "suite")._kernel_proofs
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for rank in range(8):
            folder = root / f"rank-{rank}"
            folder.mkdir()
            for name in ("joint", "adds"):
                rows = [
                    dict(rank=rank, step=step, proof=name) for step in range(201, 206)
                ]
                (folder / (name + "-checks.json")).write_text(json.dumps(rows))

        def identity(proof, crop):
            return proof

        for name in ("joint", "adds"):
            self.assertEqual(check(root, name, identity), [name] * 40)
        path = folder / "joint-extra.json"
        path.touch()
        with self.assertRaises(ValueError):
            check(root, "joint", identity)
        path.unlink()
        (folder / "joint-checks.json").unlink()
        with self.assertRaises(ValueError):
            check(root, "adds", identity)

    def callback(self):
        """Load the staged worker and simulate rank seven with fake CUDA hooks."""

        class Metrics:
            on_train_start = on_train_epoch_start = on_train_batch_start = Mock()
            on_train_batch_end = on_exception = _flush_ready = Mock()

        mocks = {
            name: Mock()
            for name in (
                "torch",
                "torch.utils.data.dataloader",
                "openfold3.core.model.layers",
                "openfold3.core.model.primitives",
                "openfold3.core.utils",
            )
        }
        mocks["torch"].cuda.memory_allocated.return_value = 0
        mocks["torch"].cuda.memory_reserved.return_value = 0
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = dict(
            PAIR_ROOT=str(self.root),
            OUT=str(self.out),
            SLURM_PROCID="7",
            RUN_KEY="candidate-smoke",
            MODE="markers",
            STOP="205",
        )
        self.enterContext(patch.dict(os.environ, env, clear=True))
        self.enterContext(patch.dict(sys.modules, mocks))
        self.enterContext(patch.object(sys, "argv", ["trace_rank.py", "fake"]))
        self.enterContext(
            patch.object(
                openbind, "metrics", SimpleNamespace(UpdateMetrics=Metrics), create=True
            )
        )
        self.enterContext(patch.object(openbind, "pilot_rank", Mock(), create=True))
        self.enterContext(patch.object(profiling, "rerun", self.runner))
        self.enterContext(patch.object(fusion, "Fusion", Mock()))
        self.enterContext(
            patch.object(stage.shadow.gate, "wait", return_value=dict(rank=7))
        )
        self.joint, self.adds = Mock(), Mock()
        self.adds.__file__ = verify_adds_control.__file__
        for name, probe in (
            ("tpf_joint_route", self.joint),
            ("verify_adds_control", self.adds),
        ):
            self.enterContext(patch.object(profiling, name, probe, create=True))
            probe.install.return_value.close.return_value = dict(name=name)
        trace = runpy.run_path(str(self.folder / "trace_rank.py"), run_name="__main__")
        self.complete = trace["PrefixComplete"]
        cb = trace["Trace"]()
        self.trainer = Mock(
            global_rank=7, global_step=200, world_size=8, optimizers=[Mock()]
        )
        self.model = Mock()
        self.model.model.named_modules.return_value = []
        with patch.dict(
            cb.on_train_start.__globals__,
            instrument=Mock(),
            pair_smoke=Mock(),
            loop_smoke=Mock(),
            stack_index_smoke=Mock(),
        ):
            cb.on_train_start(self.trainer, self.model)
        cb.on_train_epoch_start(self.trainer, self.model)
        return cb

    def test_five_updates(self):
        cb = self.callback()
        for i in range(5):
            cb.on_train_batch_start(self.trainer, self.model, None, i)
            self.trainer.global_step += 1
            cb.on_train_batch_end(self.trainer, self.model, None, None, i)
        with self.assertRaises(self.complete):
            cb.on_train_batch_start(self.trainer, self.model, None, 5)
        for op, name in (("joint", "tpf_joint_route"), ("adds", "verify_adds_control")):
            rows = json.loads((self.out / (op + "-checks.json")).read_bytes())
            self.assertEqual(
                rows,
                [dict(rank=7, step=i, proof=dict(name=name)) for i in range(201, 206)],
            )
        startup = json.loads((self.out / "startup.json").read_bytes())
        self.assertLessEqual(startup["install"], startup["installed"])
        self.assertEqual(self.adds.validate.call_count, 5)
        self.assertEqual(self.joint.validate.call_count, 5)

    def test_abort(self):
        cb = self.callback()
        cb.on_train_batch_start(self.trainer, self.model, None, 0)
        cb.on_exception(self.trainer, self.model, ValueError())
        for trial in (self.adds, self.joint):
            trial.install.return_value.remove.assert_called_once()
        cb.fusion.remove.assert_called_once()
        self.assertFalse((self.out / "prefix").exists())
