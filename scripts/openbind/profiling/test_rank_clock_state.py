"""Offline checks for replay fingerprints. The tensor fixtures use CPU only."""

import random
import subprocess
import sys
import unittest
from collections import OrderedDict
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import rank_clock_state as state


class ImportTest(unittest.TestCase):
    def test_stdlib(self):
        subprocess.run(
            [
                sys.executable,
                "-BS",
                "-c",
                "import sys; from scripts.openbind.profiling import rank_clock_state; "
                "assert not {'numpy','torch','openfold3'}.intersection(sys.modules)",
            ],
            check=True,
        )


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "requires CPU PyTorch")
class StateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import torch

        cls.np, cls.torch = np, torch

    def test_types_and_boundaries(self):
        np = self.np
        variants = [
            False,
            0,
            0.0,
            -0.0,
            0j,
            None,
            "0",
            b"0",
            np.int32(0),
            np.int64(0),
            np.float64(0),
            np.array(0),
            [0],
            (0,),
            {"x": 0},
            OrderedDict(x=0),
            {"a": 1, "b": 2},
            {"b": 2, "a": 1},
            [b"a", b"bc"],
            [b"ab", b"c"],
        ]
        hashes = {state.fingerprint(x)["sha256"] for x in variants}
        self.assertEqual(len(hashes), len(variants))
        cyclic = []
        cyclic.append(cyclic)
        for invalid in (cyclic, np.array([object()]), object(), {1, 2}):
            with self.assertRaises(ValueError):
                state.fingerprint(invalid)

    def test_exact_tensor_and_array_bytes(self):
        torch, np = self.torch, self.np
        a = torch.zeros(2, 2)
        b = a.clone()
        b[1, 1] = -0.0
        self.assertTrue(torch.equal(a, b))
        values = [
            a,
            b,
            a.t(),
            a.view(-1),
            a.long(),
            a.detach().requires_grad_(),
            np.zeros((2, 2)),
            np.zeros((2, 2)).T,
            np.zeros((2, 2), dtype=">f8"),
        ]
        self.assertEqual(
            len({state.fingerprint(v)["sha256"] for v in values}), len(values)
        )
        # Two distinct FP32 NaN payloads must not collapse to the same float.
        nan = torch.tensor([0x7FC00001, 0x7FC00002], dtype=torch.int32).view(
            torch.float32
        )
        self.assertNotEqual(
            state.fingerprint(nan[0].clone()), state.fingerprint(nan[1].clone())
        )
        with self.assertRaises(ValueError):
            state.fingerprint(torch.empty(3, device="meta"))
        with self.assertRaises(ValueError):
            state.fingerprint(torch.eye(2).to_sparse())

    def test_chunked_views_and_scalar(self):
        torch, np = self.torch, self.np
        data = torch.arange(120, dtype=torch.bfloat16).view(1, 12, 10).transpose(1, 2)
        array = np.arange(120, dtype=np.int64).reshape(1, 10, 12)[:, :, ::-1]
        values = [
            data,
            data,
            torch.empty(0),
            torch.tensor(4.0),
            data.flatten()[:1].as_strided((1,), (0,)),
            array,
        ]
        result = state.fingerprint(values)
        self.assertEqual(result["nbytes"], 120 * (2 + 2 + 8) + 4 + 2)
        self.assertEqual(result["tensors"], 5)
        self.assertRegex(result["sha256"], "^[0-9a-f]{64}$")
        with patch.object(state, "CHUNK_BYTES", 16):
            for value in (data, array):
                pieces = list(state._pieces(value, value.nbytes))
                self.assertGreater(len(pieces), 1)
                self.assertTrue(all(v.nbytes <= 16 for v in pieces))
            self.assertEqual(state.fingerprint(values), result)
            data[0, -1, -1] = 0
            self.assertNotEqual(state.fingerprint(values), result)

    def fixture(self):
        torch = self.torch
        model = torch.nn.Module()
        model.a = torch.nn.Parameter(torch.ones(4))
        model.b = torch.nn.Parameter(torch.ones(4))
        model.tied = model.a
        model.register_buffer("version", torch.tensor(2))
        model.register_buffer("extra", torch.tensor(3), persistent=False)
        model.synced_generator = self.np.random.default_rng(17)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
        for p in model.parameters():
            optimizer.state[p] = dict(
                step=torch.tensor(5.0),
                exp_avg=torch.zeros_like(p),
                exp_avg_sq=torch.ones_like(p),
            )
        schedule = torch.optim.lr_scheduler.StepLR(optimizer, 20)
        loader = torch.Generator().manual_seed(35)
        trainer = SimpleNamespace(
            optimizers=[optimizer],
            lr_scheduler_configs=[
                SimpleNamespace(scheduler=schedule, interval="step", frequency=1)
            ],
            global_step=5,
            current_epoch=1,
            datamodule=SimpleNamespace(generators={"train": loader}),
            train_dataloader=SimpleNamespace(generator=loader),
        )
        ema = SimpleNamespace(
            params={k: v.clone() for k, v in model.state_dict().items()},
            decay=0.999,
            submodules_to_update=None,
        )
        ema.state_dict = lambda: OrderedDict(params=ema.params, decay=ema.decay)
        params = dict(model.named_parameters())
        manager = SimpleNamespace(
            _params_to_update=params,
            grad_accumulator={k: torch.zeros_like(p) for k, p in params.items()},
            parameter_participation_counts={},
            accum_count=0,
            accumulate_grad_batches=1,
            max_grad_norm=10,
            _max_norm_tensor=torch.tensor(10),
            log_grad_norm=False,
        )
        module = SimpleNamespace(
            device=torch.device("cpu"),
            model=model,
            ema=ema,
            grad_manager=manager,
            confidence_param_names={"b"},
        )
        return trainer, module

    def test_live_state_partition(self):
        trainer, module = self.fixture()
        params = list(module.model.parameters())
        versions = [p._version for p in params]
        before = state.training_state(trainer, module)
        self.assertEqual(versions, [p._version for p in params])
        self.assertTrue(all(p.grad is None for p in params))
        self.assertEqual(tuple(before), state.GROUPS)
        self.assertEqual(
            [row["tensors"] for row in before.values()], [4, 2, 4, 6, 0, 3]
        )
        self.assertEqual(before, state.training_state(*self.fixture()))
        opt = trainer.optimizers[0]
        for group, mutate in (
            ("online", lambda: module.model.a.detach().add_(1)),
            ("buffers", lambda: module.model.extra.add_(1)),
            ("ema", lambda: setattr(module.ema, "decay", 0.9)),
            ("optimizer", lambda: opt.state[module.model.b]["step"].add_(1)),
            ("optimizer", lambda: opt.param_groups[0].update(lr=0.02)),
            (
                "scheduler",
                lambda: setattr(
                    trainer.lr_scheduler_configs[0].scheduler, "last_epoch", 9
                ),
            ),
            ("grad_manager", lambda: module.grad_manager.grad_accumulator["a"].add_(1)),
            (
                "grad_manager",
                lambda: setattr(
                    module.model.a, "grad", self.torch.zeros_like(module.model.a)
                ),
            ),
        ):
            mutate()
            after = state.training_state(trainer, module)
            self.assertEqual([k for k in before if before[k] != after[k]], [group])
            before = after

    def test_optimizer_and_manager_binding(self):
        trainer, module = self.fixture()
        params = trainer.optimizers[0].param_groups[0]["params"]
        params.reverse()
        with self.assertRaises(ValueError):
            state.training_state(trainer, module)
        params.reverse()
        module.grad_manager._params_to_update["a"] = module.model.b
        with self.assertRaises(ValueError):
            state.training_state(trainer, module)

    def test_random_state_is_passive(self):
        torch, np = self.torch, self.np
        trainer, module = self.fixture()
        loader = trainer.train_dataloader.generator
        synced = module.model.synced_generator
        py, numpy = random.getstate(), np.random.get_state()
        cpu, gen = torch.get_rng_state(), loader.get_state()
        recycled = synced.bit_generator.state
        with patch.object(state, "_train_mode", return_value="train"):
            before = state.random_state(trainer, module)
            self.assertEqual(before["tensors"], 2)
            state.training_state(trainer, module)
            self.assertEqual(before, state.random_state(trainer, module))
            self.assertEqual(py, random.getstate())
            np.testing.assert_equal(numpy, np.random.get_state())
            self.assertTrue(torch.equal(cpu, torch.get_rng_state()))
            self.assertTrue(torch.equal(gen, loader.get_state()))
            self.assertEqual(recycled, synced.bit_generator.state)
            synced.integers(4)
            after = state.random_state(trainer, module)
            self.assertNotEqual(before, after)
            loader.manual_seed(12)
            self.assertNotEqual(after, state.random_state(trainer, module))
            trainer.train_dataloader.generator = torch.Generator().manual_seed(12)
            with self.assertRaises(ValueError):
                state.random_state(trainer, module)

    def test_current_device_only(self):
        torch = self.torch
        trainer, module = self.fixture()
        module.device = torch.device("cuda:3")
        with (
            patch.object(state, "_train_mode", return_value="train"),
            patch.object(torch.cuda, "current_device", return_value=3),
            patch.object(
                torch.cuda, "get_rng_state", return_value=torch.get_rng_state()
            ) as get,
        ):
            row = state.random_state(trainer, module)
            self.assertEqual(row["tensors"], 3)
            get.assert_called_once_with(module.device)
            module.device = torch.device("cuda:4")
            with self.assertRaises(ValueError):
                state.random_state(trainer, module)


if __name__ == "__main__":
    unittest.main()
