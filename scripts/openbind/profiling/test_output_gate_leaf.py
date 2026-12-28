"""CPU first-order, replay and tensor lifetime checks for the leaf variant."""

import importlib.util
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(
    all(importlib.util.find_spec(m) for m in ("torch", "triton", "gemmi")),
    "Requires PyTorch, Triton and the project runtime",
)
class LeafTest(unittest.TestCase):
    def setUp(self):
        import torch

        from scripts.openbind.profiling import (
            output_gate,
            output_gate_leaf,
            output_gate_vjp,
        )

        self.stock = output_gate
        self.leaf = output_gate_leaf
        self.vjp = output_gate_vjp
        self.gen = torch.Generator().manual_seed(42)
        self.x, self.o, self.dy = (
            torch.randn(1, 16, 16, 128, generator=self.gen).bfloat16() for _ in range(3)
        )
        self.w = torch.randn(128, 128, generator=self.gen) / 8
        self.args = tuple(t.requires_grad_() for t in (self.x, self.o, self.w))
        self.projections = []
        self.gradients = []
        self.casts = []
        self.da = None
        self.ordered = False

        def launch(x, o, cast, out, config, gate):
            self.assertEqual(cast.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(cast, self.w.detach().bfloat16()))
            self.assertFalse(torch.is_autocast_enabled("cpu"))
            self.casts.append(weakref.ref(cast))
            self.projections.append((config, gate is not None))
            s = torch.sigmoid(torch.nn.functional.linear(x, cast))
            if gate is not None:
                gate.copy_(s)
            out.copy_(o * s)

        def backward(dy, o, gate, da, do):
            self.assertFalse(torch.is_autocast_enabled("cpu"))
            self.gradients.append(1)
            self.da = weakref.ref(da)
            # Native CPU opmath differs from the ordered SM90 BF16 derivative.
            # Compare both weight lifetimes with identical math in each test.
            dg = dy * o
            if self.ordered:
                grad = (dg * (torch.ones_like(gate) - gate)) * gate
            else:
                grad = torch.ops.aten.sigmoid_backward.default(dg, gate)
            da.copy_(grad)
            do.copy_(dy * gate)

        for obj, key, value in (
            (self.stock, "SIZE", 16),
            (self.stock, "_device", lambda _: None),
            (self.stock, "_launch", launch),
            (self.vjp, "_device", lambda _: None),
            (self.vjp, "_launch", backward),
            (self.stock, "_vjp", self.vjp.fused),
        ):
            self.enterContext(patch.object(obj, key, value))

    def _run(self, fn, mode):
        import torch
        from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

        self.projections.clear()
        self.gradients.clear()
        with torch.set_grad_enabled(mode != "no_grad"), torch.autocast("cpu"):
            if mode == "checkpoint":
                with set_checkpoint_early_stop(False):
                    y = checkpoint(fn, *self.args, use_reentrant=False)
            else:
                y = fn(*self.args)
        if mode == "no_grad":
            self.assertFalse(y.requires_grad)
            return (y,)
        grads = torch.autograd.grad(y, self.args, self.dy)
        self.assertEqual(grads[-1].dtype, torch.float32)
        return (y.detach(), *grads)

    def _same(self, result, ref):
        import torch

        for a, b in zip(result, ref, strict=True):
            self.assertEqual(
                (a.shape, a.stride(), a.dtype), (b.shape, b.stride(), b.dtype)
            )
            self.assertTrue(torch.equal(a.view(torch.int16), b.view(torch.int16)))

    def test_replay(self):
        import torch

        original = (*self.args, self.dy)
        copies = tuple(t.detach().clone() for t in original)
        state = torch.get_rng_state()
        for self.ordered in (False, True):
            for mode in ("no_grad", "plain", "checkpoint"):
                ref = self._run(self.stock.project, mode)
                if not self.ordered:
                    self._same(ref, self._run(self.stock.reference, mode))
                for name in self.stock.CONFIGS:

                    def variant(x, o, w, config=name):
                        return self.leaf.project(x, o, w, config)

                    self._same(self._run(variant, mode), ref)
                    self.assertEqual(
                        self.projections,
                        [(name, mode != "no_grad")]
                        * (2 if mode == "checkpoint" else 1),
                    )
                    self.assertEqual(len(self.gradients), int(mode != "no_grad"))
        self._same(original, copies)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_lifetime(self):
        import torch

        check = self
        calls = []
        saved = []
        transient = []

        def pack(t):
            saved.append(t.detach())
            return saved[-1]

        class Lifetime(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func is torch.Tensor.mm:
                    calls.append(tuple(args[1].shape))
                    if len(calls) == 1:
                        transient.append(weakref.ref(args[1]))
                    else:
                        check.assertIsNone(transient[0]())
                if func is torch.Tensor.float:
                    check.assertIsNone(check.da())
                    calls.append("fp32")
                return func(*args, **(kwargs or {}))

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            self.leaf.project(*self.args)
        self.assertEqual(len(saved), 4)
        for t, arg in zip(saved[:3], self.args, strict=True):
            self.assertEqual((t.dtype, t.data_ptr()), (arg.dtype, arg.data_ptr()))
        self.assertIsNone(self.casts[0]())
        # Invoke the callback with the captured tensors so TorchFunctionMode
        # observes the inner operations directly.
        ctx = SimpleNamespace(saved_tensors=saved, needs_input_grad=(True,) * 3)
        with Lifetime():
            self.leaf._Leaf.backward(ctx, self.dy)
        self.assertEqual(calls, [(128, 128), (256, 128), "fp32"])

    def test_partial_gradients_and_guards(self):
        import torch

        for index in range(3):
            args = tuple(
                t.detach().requires_grad_(i == index) for i, t in enumerate(self.args)
            )
            leaf = self.leaf.project(*args)
            native = self.stock.reference(*args)
            self._same(
                torch.autograd.grad(leaf, args[index], self.dy),
                torch.autograd.grad(native, args[index], self.dy),
            )
        with self.assertRaises(ValueError):
            self.leaf.project(self.x, self.o, self.w.bfloat16())
        with self.assertRaises(ValueError):
            self.leaf.project(self.x, self.x, self.w)
        y = self.leaf.project(*self.args)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            torch.autograd.grad(y, self.args, self.dy.transpose(1, 2))


if __name__ == "__main__":
    unittest.main()
