"""Synthetic CPU checks for the single-batch layout shadow."""

import gc
import unittest
import weakref
from importlib.util import find_spec
from unittest.mock import patch

from scripts.openbind.profiling import bmm_pack_trial as trial
from scripts.openbind.profiling import test_bmm_observer as fixture


def example():
    return dict(
        version=1,
        crop=768,
        sites=8,
        forward=8,
        recompute=8,
        backward=16,
        verified_operands=64,
        verified_products=32,
        verified_strides=32,
        rng_checks=32,
    )


class ReceiptTest(unittest.TestCase):
    def test_proof_and_layout_pin(self):
        self.assertEqual(trial.fingerprint(fixture.example()), trial.OBSERVATION)
        self.assertEqual(trial.validate(example()), example())
        for k, v in example().items():
            for bad in (v + 1, float(v), True):
                with self.subTest(key=k, bad=bad), self.assertRaises(ValueError):
                    trial.validate(example() | {k: bad})
        with self.assertRaises(ValueError):
            trial.validate(example() | {"extra": 1})
        with self.assertRaises(ValueError):
            trial.validate(example(), crop=8)


@unittest.skipUnless(find_spec("torch"), "PyTorch unavailable")
class TrialTest(unittest.TestCase):
    def setUp(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.model, self.layers = fixture.build()
        self.data = trial.probe.fixture("cpu", 8)

    def attach(self):
        import torch

        tracker = trial._install(self.model, 8, torch.device("cpu"))
        self.addCleanup(tracker.remove)
        return tracker

    def run_step(self, nested=False):
        import torch
        from torch.utils._python_dispatch import _get_current_dispatch_mode
        from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

        x, y, u = self.data
        with torch.autocast("cpu", torch.bfloat16):
            with (
                torch.autocast("cpu", enabled=False),
                set_checkpoint_early_stop(not nested),
            ):
                # With no later consumer saving the result, the first unpack
                # can land inside the BmmBackward0 pre/post bracket itself.
                outputs = tuple(
                    checkpoint(
                        layer._combine_projections if nested else layer,
                        x,
                        y,
                        use_reentrant=False,
                    )
                    for layer in [*self.layers, self.model.unrelated]
                )
            grads = torch.autograd.grad(outputs, (x, y), [u] * len(outputs))
        self.assertIsNone(_get_current_dispatch_mode())
        return *outputs, *grads

    def test_all_dispatches_no_retained_values(self):
        import torch

        expected = self.run_step()
        before = torch.get_rng_state()
        tracker = self.attach()
        pack = trial.probe.pack
        refs = []

        def traced(x):
            value = pack(x)
            refs.append(weakref.ref(value))
            return value

        with patch.object(trial.probe, "pack", traced):
            observed = self.run_step()
        trial.probe.same(expected, observed)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(len(refs), 64)
        refs.extend(weakref.ref(x) for x in (*self.data, *observed))
        del observed, expected, self.data
        gc.collect()
        self.assertTrue(all(t() is None for t in refs))
        self.assertEqual(tracker.close(), example() | {"crop": 8})
        for layer in self.layers:
            self.assertNotIn("_combine_projections", vars(layer))

    def test_nested_replay_counted_once(self):
        expected = self.run_step(nested=True)
        tracker = self.attach()
        trial.probe.same(expected, self.run_step(nested=True))
        for site in tracker.sites:
            self.assertEqual(
                [v["phase"] for v in site["visits"]],
                ["forward", "backward", "recompute"],
            )
        self.assertEqual(tracker.close(), example() | {"crop": 8})

    def test_returns_packed_product_and_checks_bits_and_strides(self):
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode

        class Products(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                if func is torch.ops.aten.bmm.default and args[0].is_contiguous():
                    if error == "bit":
                        out.view(torch.int32)[0, 0, 0] ^= 1
                    if error == "stride":
                        out = out.transpose(-1, -2).contiguous().transpose(-1, -2)
                    pointers.append(out.data_ptr())
                return out

        for error in ("none", "bit", "stride"):
            tracker = self.attach()
            pointers = []
            with Products():
                if error == "none":
                    result = self.layers[0]._combine_projections(*self.data[:2])
                    self.assertEqual(pointers, [result.data_ptr()])
                else:
                    with self.assertRaises(ValueError):
                        self.layers[0](*self.data[:2])
            with self.assertRaises(ValueError):
                tracker.close()

    def test_bad_operand_and_rng_abort_without_leaking_mode(self):
        import torch
        from torch.utils._python_dispatch import _get_current_dispatch_mode

        pack = trial.probe.pack
        for fault in ("forward", "rng", "backward"):
            tracker = self.attach()

            def changed(x, fault=fault):
                y = pack(x)
                if fault == "forward" and x.dtype == torch.float32:
                    y.view(torch.int32)[0, 0, 0] ^= 1
                elif fault == "rng":
                    torch.rand(())
                elif fault == "backward" and x.dtype == torch.bfloat16:
                    y.view(torch.int16)[0, 0, 0] ^= 1
                return y

            with (
                self.subTest(fault=fault),
                torch.random.fork_rng(devices=[]),
                patch.object(trial.probe, "pack", changed),
                self.assertRaises(ValueError),
            ):
                self.run_step()
            self.assertTrue(tracker.failed)
            self.assertFalse(tracker.active)
            self.assertIsNone(_get_current_dispatch_mode())
            with self.assertRaises(ValueError):
                tracker.close()

    def test_wrong_layout_and_cleanup(self):
        import torch

        with self.assertRaises(ValueError):
            trial.install(self.model, crop=8)
        tracker = self.attach()
        with self.assertRaises(ValueError):
            self.layers[0](self.data[0].transpose(1, 2), self.data[1])
        tracker.remove()
        tracker = self.attach()
        x, y, u = self.data
        z = self.layers[0](x, y)
        tracker.remove()
        torch.autograd.grad(z, (x, y), u)
        self.assertEqual(tracker.checks, 1)
        with self.assertRaises(ValueError):
            tracker.close()
        self.layers[-1]._outgoing = True
        with self.assertRaises(ValueError):
            self.attach()
        for layer in self.layers:
            self.assertNotIn("_combine_projections", vars(layer))
