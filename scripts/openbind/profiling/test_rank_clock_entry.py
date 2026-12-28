"""Synthetic rank-entry checks, including Lightning's CPU transfer dispatch."""

import json
import os
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import rank_clock_entry as entry


def fp(n):
    return dict(sha256=f"{n:064x}", tensors=1, nbytes=128)


def token(device):
    return SimpleNamespace(shape=(1, 384), device=device)


class Metrics:
    def on_train_epoch_start(self, trainer, pl_module):
        return "started"

    def on_train_epoch_end(self, trainer, pl_module):
        return "finished"


class Model:
    training = True

    def __init__(self):
        self.hooks = []
        self.param = SimpleNamespace(grad=None)

    def parameters(self):
        return [self.param]

    def register_forward_pre_hook(self, fn, *, with_kwargs):
        assert with_kwargs
        self.hooks.append(fn)
        return SimpleNamespace(remove=lambda: self.hooks.remove(fn))

    def __call__(self, batch):
        for hook in self.hooks:
            assert hook(self, (batch,), {}) is None
        batch.pop("at_entry")


class Data:
    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        batch.pop("atom_array")
        return dict(token_mask=token(device), at_entry=True)


class EntryTests(unittest.TestCase):
    @contextmanager
    def observed(self, state, rank=3, boundary=False, reduce=False, stable=False):
        events = []
        pilot = SimpleNamespace(_configure_torch_backend=lambda: events.append("setup"))
        original = pilot._configure_torch_backend
        methods = Metrics.on_train_epoch_start, Metrics.on_train_epoch_end

        def load():
            self.assertEqual(events, ["setup"])
            events.append("imports")
            return Metrics, state

        with (
            patch.object(entry, "_pilot", return_value=pilot),
            patch.object(entry, "_imports", side_effect=load),
        ):
            try:
                with entry.observe(
                    rank, boundary=boundary, reduce=reduce, stable=stable
                ) as probe:
                    with self.assertRaises(ValueError):
                        probe.result()
                    with self.assertRaises(ValueError):
                        probe.boundary_result()
                    with self.assertRaises(ValueError):
                        probe.reduce_result()
                    with self.assertRaises(ValueError):
                        probe.stable_result()
                    with self.assertRaises(ValueError), entry.observe(rank):
                        self.fail("Nested observer")
                    self.assertFalse(events)
                    pilot._configure_torch_backend()
                    self.assertEqual(events, ["setup", "imports"])
                    yield probe
            finally:
                self.assertIs(pilot._configure_torch_backend, original)
                self.assertEqual(
                    (Metrics.on_train_epoch_start, Metrics.on_train_epoch_end), methods
                )

    def exercise(self, fault=None, *, reduce=False, stable=False):
        cpu = SimpleNamespace(type="cpu")
        device = SimpleNamespace(type="cuda", index=3)
        trainer = SimpleNamespace(
            num_nodes=1,
            world_size=8,
            global_rank=3,
            local_rank=3,
            global_step=5,
            current_epoch=1,
            max_epochs=2,
            datamodule=Data(),
            strategy=SimpleNamespace(root_device=device),
        )
        module = SimpleNamespace(
            training=True,
            model=Model(),
            device=device,
            grad_manager=SimpleNamespace(device=cpu, accum_count=0),
            ema=SimpleNamespace(device=cpu),
            per_sample_grad_clipping=True,
            automatic_optimization=False,
        )
        metrics = Metrics()
        rng = 100
        seen = []

        def snapshot(batch):
            nonlocal rng
            where = batch["token_mask"].device.type
            self.assertIn("atom_array" if where == "cpu" else "at_entry", batch)
            if fault == where + "_rng":
                rng += 1
            seen.append(where)
            return fp(2 * trainer.global_step + int(where == "cuda"))

        def training(t, m):
            nonlocal rng
            self.assertIs(t, trainer)
            self.assertIs(m, module)
            self.assertEqual(t.global_step, 5)
            if fault == "state_rng":
                rng += 1
            seen.append("training")
            return {"online": fp(9)}

        state = SimpleNamespace(
            fingerprint=snapshot,
            training_state=training,
            random_state=lambda t, m: fp(rng),
        )
        if fault == "rank":
            trainer.local_rank = 2
        if fault == "device":
            device.index = 4
        if fault == "world":
            trainer.world_size = 16
        if fault == "start":
            trainer.global_step = 4
        try:
            with self.observed(
                state, boundary=reduce or stable, reduce=reduce, stable=stable
            ) as probe:
                self.assertEqual(
                    metrics.on_train_epoch_start(trainer, module), "started"
                )
                for i in range(5):
                    batch = dict(token_mask=token(cpu), atom_array="private")
                    move = trainer.datamodule.transfer_batch_to_device
                    if fault == "transfer":
                        batch["token_mask"].device = device
                    if fault == "skip_cpu":
                        module.model(batch)
                    moved = move(batch, device, 0)
                    self.assertNotIn("atom_array", batch)
                    if fault == "duplicate_cpu":
                        move(batch, device, 0)
                    if fault == "abort":
                        raise RuntimeError("synthetic trainer error")
                    # The model argument may be a new dictionary after DDP.
                    rng += 1
                    module.ema.device = device
                    if fault != "placement":
                        module.grad_manager.device = device
                    if fault != "stale" or not i:
                        module.model.param.grad = None
                    if fault != "skip_model":
                        module.model(dict(moved))
                    if fault == "duplicate_model":
                        module.model(dict(moved))
                    module.model.param.grad = object()
                    trainer.global_step += 1
                    if fault == "short":
                        break
                if fault == "last":
                    trainer.global_step -= 1
                if fault != "missing_end":
                    self.assertEqual(
                        metrics.on_train_epoch_end(trainer, module), "finished"
                    )
                    self.assertFalse(module.model.hooks)
        finally:
            self.assertFalse(module.model.hooks)
            self.assertNotIn("transfer_batch_to_device", vars(trainer.datamodule))
        self.assertEqual(seen, ["cpu", "training", "cuda"] + ["cpu", "cuda"] * 4)
        if reduce:
            with self.assertRaises(ValueError):
                probe.stable_result()
            return probe.reduce_result()
        if stable:
            with self.assertRaises(ValueError):
                probe.reduce_result()
            return probe.stable_result()
        return probe.result()

    def test_complete_resume(self):
        row = self.exercise()
        self.assertEqual(
            row,
            dict(
                rank=3,
                state={"online": fp(9)},
                draws=[
                    dict(
                        step=i + 6,
                        cpu=fp(10 + i * 2),
                        device=fp(11 + i * 2),
                        rng=fp(101 + i),
                    )
                    for i in range(5)
                ],
            ),
        )
        self.assertNotIn("private", json.dumps(row))

    def test_reject_placement_order_and_mutation(self):
        for rank in (True, -1, 8):
            with self.assertRaises(ValueError), entry.observe(rank):
                self.fail("Invalid rank")
        for fault in (
            "rank",
            "device",
            "world",
            "start",
            "transfer",
            "skip_cpu",
            "duplicate_cpu",
            "skip_model",
            "duplicate_model",
            "placement",
            "stale",
            "short",
            "last",
            "missing_end",
            "cpu_rng",
            "cuda_rng",
            "state_rng",
        ):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.exercise(fault)
        with self.assertRaisesRegex(RuntimeError, "synthetic trainer"):
            self.exercise("abort")

    def test_reduce_scope_and_abort(self):
        from scripts.openbind.profiling import (
            rank_clock_boundary,
            rank_clock_reduce,
            rank_clock_stable,
        )

        for bad in (
            dict(reduce=True),
            dict(boundary=True, reduce=1),
            dict(boundary=True, reduce=True, restart=object()),
            dict(stable=True),
            dict(boundary=True, stable=1),
            dict(boundary=True, reduce=True, stable=True),
            dict(boundary=True, stable=True, restart=object()),
        ):
            with self.assertRaises(ValueError), entry.observe(0, **bad):
                self.fail("Unsupported reduction mode")
        events = []

        @contextmanager
        def observer(module, *state):
            name = "boundary" if state else mode
            events.append(name)
            try:
                yield SimpleNamespace(result=lambda: tuple(events))
            finally:
                events.append("closed " + name)

        for mode, active, inactive in (
            ("reduce", rank_clock_reduce, rank_clock_stable),
            ("stable", rank_clock_stable, rank_clock_reduce),
        ):
            expected = ("boundary", mode, "closed " + mode, "closed boundary")
            with (
                self.subTest(mode=mode),
                patch.object(rank_clock_boundary, "observe", observer),
                patch.object(active, "observe", observer),
                patch.object(inactive, "observe", side_effect=AssertionError),
            ):
                events.clear()
                self.assertEqual(self.exercise(**{mode: True}), expected)
                events.clear()
                with self.assertRaisesRegex(RuntimeError, "synthetic trainer"):
                    self.exercise("abort", **{mode: True})
                self.assertEqual(tuple(events), expected)

    def test_boundary_private_publication(self):
        self.private_publication("boundary")
        self.private_publication("reduce")
        self.private_publication("stable")

    def test_restart_installs_both_after_one_backend_setup(self):
        from scripts import openbind
        from scripts.openbind.profiling import rank_clock_compare_entry as compare
        from scripts.openbind.profiling import rank_clock_publication as publication
        from scripts.openbind.profiling import rank_clock_publish as publish
        from scripts.openbind.profiling import rank_clock_resume as resume
        from scripts.openbind.profiling.test_rank_clock_publish import fake

        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        (root / "selection").write_text("restart\n")
        runtime, calls = fake()
        trainer = runtime[0]()
        device = SimpleNamespace(type="cuda", index=0)
        trainer.strategy.root_device = device
        trainer.num_nodes = trainer.current_epoch = 1
        trainer.max_epochs = 2
        trainer.local_rank = 0
        trainer.datamodule = Data()
        module = SimpleNamespace(
            training=True,
            model=Model(),
            device=device,
            per_sample_grad_clipping=True,
            automatic_optimization=False,
            grad_manager=SimpleNamespace(device=device, accum_count=0),
            ema=SimpleNamespace(device=device),
        )
        state = SimpleNamespace(
            training_state=lambda *_: dict.fromkeys(compare.STATE, fp(1)),
            random_state=lambda *_: fp(2),
            fingerprint=lambda *_: fp(3),
        )

        def setup():
            calls.append("setup")

        pilot = SimpleNamespace(_configure_torch_backend=setup)
        original = runtime[0].save_checkpoint

        def main(config):
            pilot._configure_torch_backend()
            self.assertIsNot(runtime[0].save_checkpoint, original)
            callback = Metrics()
            trainer.global_step = 5
            callback.on_train_epoch_start(trainer, module)
            for _ in range(5):
                batch = dict(
                    atom_array=None, token_mask=token(SimpleNamespace(type="cpu"))
                )
                module.model(
                    trainer.datamodule.transfer_batch_to_device(batch, device, 0)
                )
                trainer.global_step += 1
            callback.on_train_epoch_end(trainer, module)
            trainer.save_checkpoint(config.parent / "checkpoints/1-10.ckpt")

        pilot.main = main
        for role in ("control", "repeat"):
            for kind in ("entry", "publish"):
                (root / kind / role).mkdir(parents=True)
            path = root / role / "runs/replay-cueq-384-9901/runner.yaml"
            path.parent.mkdir(mode=0o700, parents=True)
            path.touch()
            (path.parent / "checkpoints").mkdir(mode=0o700)
            env = dict(
                ROOT=str(root),
                ROLE=role,
                SLURM_PROCID="0",
                SLURM_JOB_ID="9901",
                SLURM_NTASKS="8",
                SLURM_JOB_NUM_NODES="1",
            )
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(openbind, "pilot_rank", pilot, create=True),
                patch.object(entry, "_imports", return_value=(Metrics, state)),
                patch.object(publish, "_imports", return_value=runtime),
                patch.object(resume, "Restart") as guard,
            ):
                with self.assertRaises(ValueError):
                    publication.run(path)
                compare.run(path)
                guard.assert_called_once_with(root, role, 0)
                guard.return_value.install.assert_called_once()
                self.assertEqual(guard.return_value.before_forward.call_count, 5)
                guard.return_value.publish.assert_called_once_with()
            self.assertIs(pilot._configure_torch_backend, setup)
            self.assertIs(runtime[0].save_checkpoint, original)
            self.assertFalse(module.model.hooks)
            proof = json.loads((root / "publish" / role / "rank-0.json").read_bytes())
            self.assertIn("local" if role == "repeat" else "control", proof)
            compare.validate(
                json.loads((root / "entry" / role / "rank-0.json").read_bytes()), 0
            )
        self.assertEqual(calls.count("setup"), 2)
        self.assertEqual(calls.count("serialize"), 2)
        self.assertEqual(calls.count("commit"), 1)

    def private_publication(self, mode):
        from scripts import openbind
        from scripts.openbind.profiling import rank_clock_compare_entry as compare
        from scripts.openbind.profiling.test_rank_clock_boundary import example

        if mode == "stable":
            from scripts.openbind.profiling.test_rank_clock_stable import (
                example as counts,
            )
        else:
            from scripts.openbind.profiling.test_rank_clock_reduce import (
                example as counts,
            )

        for bad in (dict(boundary=1), dict(boundary=True, restart=object())):
            with self.assertRaises(ValueError), entry.observe(0, **bad):
                self.fail("Unsupported boundary mode")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "selection").write_text(mode + "\n")
            path = root / "repeat/runs/replay-cueq-384-9901/runner.yaml"
            path.parent.mkdir(parents=True)
            path.touch()
            inputs = root / "entry/repeat/rank-3.json"
            target = root / "boundary/repeat/rank-3.json"
            proof = (
                root
                / ("stable" if mode == "stable" else "reduce")
                / "repeat/rank-3.json"
            )
            if mode != "boundary":
                proof.parent.mkdir(parents=True)
            inputs.parent.mkdir(parents=True)
            target.parent.parent.mkdir()
            calls = []
            row = dict(
                rank=3,
                state=dict.fromkeys(compare.STATE, fp(1)),
                draws=[
                    dict(step=s, **dict.fromkeys(compare.DRAW, fp(s)))
                    for s in compare.STEPS
                ],
            )
            fake = SimpleNamespace(result=lambda: row, boundary_result=example)
            if mode != "boundary":
                setattr(fake, f"{mode}_result", lambda: counts(atoms=7))
            env = dict(
                ROOT=str(root),
                ROLE="repeat",
                SLURM_PROCID="3",
                SLURM_JOB_ID="9901",
                SLURM_NTASKS="8",
            )
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(
                    openbind,
                    "pilot_rank",
                    SimpleNamespace(main=calls.append),
                    create=True,
                ),
                patch.object(entry, "observe", return_value=nullcontext(fake)) as watch,
            ):
                target.parent.symlink_to(inputs.parent)
                with self.assertRaises(ValueError):
                    compare.run(path)
                target.parent.unlink()
                target.parent.mkdir()
                target.touch()
                with self.assertRaises(ValueError):
                    compare.run(path)
                target.unlink()
                if mode != "boundary":
                    proof.touch()
                    with self.assertRaises(ValueError):
                        compare.run(path)
                    proof.unlink()
                    with (
                        patch.object(fake, f"{mode}_result", return_value=counts(8)),
                        self.assertRaises(ValueError),
                    ):
                        compare.run(path)
                    self.assertFalse(
                        inputs.exists() or target.exists() or proof.exists()
                    )
                    calls.clear()
                    watch.reset_mock()
                compare.run(path)
                with self.assertRaises(ValueError):
                    compare.run(path)
            watch.assert_called_once_with(
                3,
                restart=None,
                boundary=True,
                reduce=mode == "reduce",
                stable=mode == "stable",
            )
            self.assertEqual(calls, [path])
            self.assertEqual(json.loads(inputs.read_text()), row)
            self.assertEqual(
                json.loads(target.read_text()),
                dict(rank=3, step=6, fingerprints=example()),
            )
            if mode != "boundary":
                self.assertEqual(
                    json.loads(proof.read_text()), dict(rank=3, proof=counts(7))
                )
            else:
                self.assertFalse(proof.exists())

    @unittest.skipUnless(
        find_spec("torch") and find_spec("numpy"), "requires CPU PyTorch"
    )
    def test_boundary_epoch_scope(self):
        import torch

        from scripts.openbind.profiling import rank_clock_state
        from scripts.openbind.profiling.test_rank_clock_boundary import fixture

        state = SimpleNamespace(
            fingerprint=rank_clock_state.fingerprint,
            training_state=lambda t, m: {"online": fp(1)},
            random_state=lambda t, m: fp(2),
        )
        trainer = SimpleNamespace(
            global_step=5,
            datamodule=SimpleNamespace(
                transfer_batch_to_device=lambda b, device, idx: b
            ),
        )
        module, batch, seen = fixture(torch)
        module.ema = SimpleNamespace(device=module.device)
        module.grad_manager = SimpleNamespace(device=module.device, accum_count=0)
        metrics = Metrics()
        with (
            patch.object(entry._Probe, "_check"),
            self.observed(state, boundary=True) as probe,
        ):
            metrics.on_train_epoch_start(trainer, module)
            for i in range(5):
                module.model.zero_grad(set_to_none=True)
                moved = trainer.datamodule.transfer_batch_to_device(
                    batch, module.device, 0
                )
                loss = module.loss(*module.model(moved))[0]
                if not i:
                    expected = {
                        k: state.fingerprint(t.detach()) for k, t in seen.items()
                    }
                loss.backward()
                trainer.global_step += 1
                module.global_step += 1
            metrics.on_train_epoch_end(trainer, module)
            with self.assertRaises(ValueError):
                probe.boundary_result()
        self.assertEqual(probe.boundary_result(), expected)
        self.assertEqual(len(probe.result()["draws"]), 5)
        for layer in (*module.model.modules(), module.loss):
            self.assertFalse(layer._forward_pre_hooks or layer._forward_hooks)

    @unittest.skipUnless(find_spec("pytorch_lightning"), "optional Lightning runtime")
    def test_installed_transfer_and_zero_grad(self):
        # Real Lightning method lookup with a CPU-only toy module and optimizer.
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, XDG_CACHE_HOME=tmp, MPLCONFIGDIR=tmp),
        ):
            import numpy as np
            import pytorch_lightning as pl
            import torch
            from pytorch_lightning.core.optimizer import LightningOptimizer
            from pytorch_lightning.strategies.strategy import Strategy
            from pytorch_lightning.trainer.connectors.data_connector import (
                _DataHookSelector,
            )

            from scripts.openbind.profiling import rank_clock_state as state
            from scripts.openbind.profiling.test_rank_clock_state import StateTests

            self.assertEqual(pl.__version__, "2.6.1")
            fixture = StateTests()
            fixture.torch, fixture.np = torch, np
            trainer, objects = fixture.fixture()

            class Transfer(pl.LightningDataModule):
                def transfer_batch_to_device(self, batch, device, dataloader_idx):
                    marker = batch.pop("atom_array")
                    out = super().transfer_batch_to_device(
                        batch, device, dataloader_idx
                    )
                    out["marker"] = marker
                    return out

            module = pl.LightningModule()
            data = Transfer()
            data.generators = trainer.datamodule.generators
            trainer.datamodule = data
            trainer.lightning_module = module
            trainer.strategy = SimpleNamespace(
                lightning_module=module, root_device=module.device
            )
            trainer.profiler = SimpleNamespace(profile=lambda name: nullcontext())
            trainer._data_connector = SimpleNamespace(
                _datahook_selector=_DataHookSelector(module, data)
            )
            module.trainer = trainer
            module.ema, module.grad_manager = objects.ema, objects.grad_manager
            module.ema.device = module.grad_manager.device = module.device
            module.model = objects.model
            module.confidence_param_names = objects.confidence_param_names
            module.model.forward = lambda batch: (module.model.a + module.model.b).sum()
            optimizer = LightningOptimizer(trainer.optimizers[0])
            metrics = Metrics()
            expected = []
            before = state.training_state(trainer, module)
            with (
                patch.object(state, "_train_mode", return_value="train"),
                patch.object(entry._Probe, "_check"),  # CUDA placement tested above.
                self.observed(state) as probe,
            ):
                metrics.on_train_epoch_start(trainer, module)
                for i in range(5):
                    batch = dict(token_mask=torch.ones(1, 384), atom_array=i)
                    cpu = state.fingerprint(batch)
                    moved = Strategy.batch_to_device(trainer.strategy, batch)
                    self.assertNotIn("atom_array", batch)
                    if i:
                        self.assertIsNotNone(module.model.a.grad)
                    optimizer.zero_grad()
                    self.assertIsNone(module.model.a.grad)
                    expected.append(
                        dict(
                            step=6 + i,
                            cpu=cpu,
                            device=state.fingerprint(moved),
                            rng=state.random_state(trainer, module),
                        )
                    )
                    module.model(moved).backward()
                    trainer.global_step += 1
                metrics.on_train_epoch_end(trainer, module)
            self.assertEqual(probe.result(), dict(rank=3, state=before, draws=expected))
            self.assertFalse(module.model._forward_pre_hooks)
            self.assertNotIn("transfer_batch_to_device", vars(data))


if __name__ == "__main__":
    unittest.main()
