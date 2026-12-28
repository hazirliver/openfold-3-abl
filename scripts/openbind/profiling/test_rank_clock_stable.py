"""CPU-only checks for the first-forward deterministic scatter scope."""

import json
import random
import subprocess
import sys
import unittest
from importlib.util import find_spec

from scripts.openbind.profiling import rank_clock_boundary as boundary
from scripts.openbind.profiling import rank_clock_stable as stable
from scripts.openbind.profiling import rank_clock_state as state
from scripts.openbind.profiling.test_rank_clock_reduce import fixture


def example(atoms=7):
    return dict(version=1, step=6, calls=1, atoms=atoms, scatter_calls=2)


class ReceiptTests(unittest.TestCase):
    def test_stdlib_and_schema(self):
        row = example()
        self.assertIs(stable.validate(row), row)
        subprocess.run(
            [
                sys.executable,
                "-BS",
                "-c",
                "import json,sys; "
                "from scripts.openbind.profiling import rank_clock_stable as s;"
                "s.validate(json.load(sys.stdin));"
                "assert not {'torch','numpy','openfold3'}.intersection(sys.modules)",
            ],
            check=True,
            input=json.dumps(row),
            text=True,
        )
        for key in row:
            for bad in (True, float(row[key]), 0, -1, 16385):
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    stable.validate(row | {key: bad})
        for change in (
            dict(calls=2),
            dict(step=7),
            dict(scatter_calls=1),
            dict(extra=0),
        ):
            with self.assertRaises(ValueError):
                stable.validate(row | change)
        for bad in (None, [], {"step": 6}):
            with self.assertRaises(ValueError):
                stable.validate(bad)


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "requires CPU PyTorch")
class HookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from openfold3.core.utils.atomize_utils import aggregate_atom_feat_to_tokens

        cls.torch = torch
        cls.aggregate = staticmethod(aggregate_atom_feat_to_tokens)

    def clean(self, module):
        for layer in (*module.model.modules(), module.loss):
            self.assertFalse(layer._forward_pre_hooks)
            self.assertFalse(layer._forward_hooks)
        self.assertFalse(self.torch.overrides._get_current_function_mode_stack())

    def test_forward_only(self):
        from torch.utils.checkpoint import checkpoint

        torch = self.torch
        aggregate = self.aggregate
        flags = []

        class Record(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                enabled = torch.are_deterministic_algorithms_enabled()
                if func is torch.Tensor.scatter_add_:
                    flags.append((enabled, kwargs["dim"], torch.is_grad_enabled()))
                elif enabled:
                    raise AssertionError("Other operation ran under the scoped flag")
                return func(*args, **(kwargs or {}))

        def inner(*args):
            return checkpoint(aggregate, *args, use_reentrant=False)

        for fn in (aggregate, inner):
            module, batch, seen = fixture(torch, fn)

            def run(module=module, batch=batch):
                loss = module.loss(*module.model(batch))[0]
                self.assertFalse(torch.are_deterministic_algorithms_enabled())
                # Tensor.backward itself dispatches through Record, hiding
                # its checkpoint recomputation. Observe the latter directly.
                torch.autograd.backward(loss)
                return [
                    loss.detach(),
                    batch["x"].grad,
                    *(p.grad for p in module.model.parameters()),
                ]

            expected = run()
            module.model.zero_grad(set_to_none=True)
            batch["x"].grad = None
            seen.clear()
            rng = torch.get_rng_state()
            flags.clear()
            with (
                Record(),
                boundary.observe(module, state) as base,
                stable.observe(module) as probe,
            ):
                actual = run()
                first = seen["live"].detach()
                self.assertTrue(seen["live"].requires_grad)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                for x, y in zip(expected, actual, strict=True):
                    self.assertTrue(torch.equal(x, y))
                self.assertEqual(flags[:2], [(True, -2, True), (True, -1, True)])
                self.assertGreater(len(flags), 2)
                with self.assertRaises(ValueError):
                    probe.result()
                module.global_step = 6
                run()
                self.assertFalse(any(enabled for enabled, _, _ in flags[2:]))
            self.clean(module)
            self.assertEqual(probe.result(), example())
            self.assertEqual(base.result()["encoder"], state.fingerprint(first))

    def test_restore_even_when_scatter_raises_or_draws(self):
        import numpy as np

        torch = self.torch
        self.addCleanup(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
            warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        )
        torch.use_deterministic_algorithms(False, warn_only=True)

        class Fault(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func is torch.Tensor.scatter_add_ and kwargs["dim"] == -1:
                    random.random()
                    np.random.rand()
                    torch.rand(1)
                    if self.abort:
                        raise RuntimeError("stop")
                return func(*args, **(kwargs or {}))

        for abort in (True, False):
            module, batch, _ = fixture(torch, self.aggregate)
            fault = Fault()
            fault.abort = abort
            cpu = torch.get_rng_state()
            python = random.getstate()
            numpy = state.fingerprint(np.random.get_state())
            with (
                self.assertRaises(RuntimeError if abort else ValueError),
                fault,
                stable.observe(module) as probe,
            ):
                module.model(batch)
            with self.assertRaises(ValueError):
                probe.result()
            self.clean(module)
            self.assertTrue(torch.is_grad_enabled())
            self.assertFalse(torch.are_deterministic_algorithms_enabled())
            self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())
            self.assertTrue(torch.equal(cpu, torch.get_rng_state()))
            self.assertEqual(python, random.getstate())
            self.assertEqual(numpy, state.fingerprint(np.random.get_state()))

    def test_reject_drift_and_close_on_failure(self):
        torch = self.torch
        aggregate = self.aggregate

        def wrong_helper(*args):
            result = aggregate(*args)
            return result.clone()

        def extra(*args):
            result = aggregate(*args)
            aggregate(*args)
            return result

        def other_scatter(*args):
            torch.zeros(1, 385).scatter_add_(
                dim=-1, index=torch.zeros(1, 7, dtype=torch.long), src=torch.ones(1, 7)
            )
            return aggregate(*args)

        for name, fn in (
            ("no_forward", aggregate),
            ("duplicate", aggregate),
            ("step", aggregate),
            ("eval", aggregate),
            ("shape", aggregate),
            ("extra", extra),
            ("other", other_scatter),
            ("mask", lambda *a: aggregate(a[0].clone(), *a[1:])),
            ("projection", lambda *a: aggregate(*a[:3], a[3].detach(), *a[4:])),
            ("sum", lambda *a: aggregate(*a[:5], "sum")),
            ("output", wrong_helper),
        ):
            module, batch, _ = fixture(torch, fn, name)
            if name == "step":
                module.global_step += 1
            if name == "eval":
                module.model.eval()
            if name == "shape":
                batch["token_mask"] = torch.ones(1, 383)
            with (
                self.subTest(name=name),
                self.assertRaises(ValueError),
                stable.observe(module) as probe,
            ):
                if name != "no_forward":
                    module.model(batch)
            with self.assertRaises(ValueError):
                probe.result()
            self.clean(module)
            self.assertFalse(torch.are_deterministic_algorithms_enabled())
