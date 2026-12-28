"""Synthetic single-product, distribution of work, and fail-closed checks."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

from scripts.openbind.profiling import bmm_pack_fast as fast
from scripts.openbind.profiling import bmm_pack_trial as trial
from scripts.openbind.profiling import test_bmm_observer as fixture
from scripts.openbind.profiling import test_bmm_pack_trial as shadow


def example():
    return dict(
        version=1,
        crop=768,
        sites=8,
        forward=8,
        recompute=8,
        backward=16,
        packed_operands=64,
        packed_products=32,
    )


class ProofTest(unittest.TestCase):
    def test_timing_coverage_only(self):
        self.assertEqual(fast.validate(example()), example())
        for field, n in example().items():
            for bad in (n + 1, float(n), True):
                with (
                    self.subTest(field=field, value=bad),
                    self.assertRaises(ValueError),
                ):
                    fast.validate(example() | {field: bad})
        for row in (shadow.example(), example() | {"verified_products": 32}):
            with self.assertRaises(ValueError):
                fast.validate(row)
        with self.assertRaises(ValueError):
            trial.validate(example())


@unittest.skipUnless(find_spec("torch"), "PyTorch unavailable")
class TimingTest(unittest.TestCase):
    def setUp(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.model, self.layers = fixture.build()
        self.data = trial.probe.fixture("cpu", 8)

    def attach(self):
        import torch

        # Use the real setup code with the trial's private CPU fixture size.
        scope = trial._install(self.model, 8, torch.device("cpu"))
        with patch.object(trial, "install", return_value=scope) as install:
            tracker = fast.install(self.model)
            install.assert_called_once_with(self.model, crop=768)
        self.addCleanup(tracker.remove)
        return tracker

    def step(self, nested=False):
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode
        from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

        events = []

        class Count(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func is torch.ops.aten.bmm.default:
                    events.append((args[0].dtype, *(x.is_contiguous() for x in args)))
                return func(*args, **(kwargs or {}))

        x, y, u = self.data
        with Count(), torch.autocast("cpu", torch.bfloat16):
            with (
                torch.autocast("cpu", enabled=False),
                set_checkpoint_early_stop(not nested),
            ):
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
        return (*outputs, *grads), events

    def test_exactly_one_product_and_no_shadow(self):
        import torch
        from torch.utils._python_dispatch import _get_current_dispatch_mode

        for nested in (False, True):
            baseline, original = self.step(nested)
            rng = torch.get_rng_state()
            with (
                patch.object(trial.probe, "same", side_effect=AssertionError),
                patch.object(trial.probe, "rng", side_effect=AssertionError),
                patch.object(trial._Trial, "product", side_effect=AssertionError),
                patch.object(torch.cuda, "synchronize", side_effect=AssertionError),
            ):
                tracker = self.attach()
                answer, actual = self.step(nested)
                self.assertEqual(tracker.close(), example() | {"crop": 8})
            self.assertIsNone(_get_current_dispatch_mode())
            self.assertEqual(len(original), 36)
            self.assertEqual(len(actual), len(original))
            for dtype in (torch.float32, torch.bfloat16):
                self.assertEqual(original.count((dtype, False, False)), 18)
                self.assertEqual(actual.count((dtype, True, True)), 16)
                self.assertEqual(actual.count((dtype, False, False)), 2)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            trial.probe.same(baseline, answer)
            for layer in self.layers:
                self.assertNotIn("_combine_projections", vars(layer))
            # A fresh update with no wrapper must still use the stock path.
            self.assertEqual(self.step(nested)[1], original)

    def test_bad_pack_or_input_aborts(self):
        import torch
        from torch.utils._python_dispatch import _get_current_dispatch_mode

        plain = trial.probe.pack
        for fault in ("input", "stride", "dtype", "shape", "backward"):
            tracker = self.attach()

            def changed(x, fault=fault):
                y = plain(x)
                if fault == "stride":
                    return y.transpose(1, 2)
                if fault == "dtype":
                    return y.double()
                if fault == "shape":
                    return y[:1]
                if fault == "backward" and x.dtype == torch.bfloat16:
                    return x
                return y

            tracker.packed.pack = changed
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                if fault == "input":
                    self.layers[0](self.data[0].transpose(1, 2), self.data[1])
                else:
                    self.step()
            self.assertTrue(tracker.scope.failed)
            self.assertFalse(tracker.scope.active)
            self.assertIsNone(_get_current_dispatch_mode())
            with self.assertRaises(ValueError):
                tracker.close()

    def test_incomplete_coverage_and_abort(self):
        import torch

        with self.assertRaises(ValueError):
            fast.install(self.model, crop=384)
        tracker = self.attach()
        with self.assertRaises(ValueError):
            tracker.close()
        tracker = self.attach()
        x, y, u = self.data
        z = self.layers[0](x, y)
        tracker.remove()
        torch.autograd.grad(z, (x, y), u)
        self.assertEqual(tracker.packed.products, 1)
        with self.assertRaises(ValueError):
            tracker.close()
        for field in ("checks", "products", "hook"):
            tracker = self.attach()
            self.step()
            if field == "checks":
                tracker.scope.checks = 1
            elif field == "products":
                tracker.packed.products = 31
            else:
                tracker.scope.sites[1]["visits"][0]["hooked"] = False
            with self.subTest(field=field), self.assertRaises(ValueError):
                tracker.close()

    def test_bad_result_and_partial_install(self):
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode

        class Change(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                return (
                    out.transpose(1, 2) if func is torch.ops.aten.bmm.default else out
                )

        tracker = self.attach()
        with Change(), self.assertRaises(ValueError):
            self.layers[0](*self.data[:2])
        tracker.remove()
        with (
            patch.object(fast, "_Packed", side_effect=ValueError),
            self.assertRaises(ValueError),
        ):
            self.attach()
        for layer in self.layers:
            self.assertNotIn("_combine_projections", vars(layer))
