"""Verify accumulation under the shared-input TriangleAttention CPU fixture."""

import unittest
from contextlib import ExitStack
from importlib.util import find_spec

from scripts.openbind.profiling import head_grad_order as order
from scripts.openbind.profiling import test_head_joint_replay as replay


@unittest.skipUnless(
    all(find_spec(m) for m in ("torch", "triton", "gemmi")), "Needs project runtime"
)
class GradientOrder(unittest.TestCase):
    def setUp(self):
        self.t = replay.JointReplay("test_equality")
        self.addCleanup(self.t.doCleanups)
        self.t.setUp()

    def run_layer(self, reverse, fwd, bwd):
        import torch

        t = self.t
        x = t.x.detach().requires_grad_()
        with torch.autocast("cpu", enabled=fwd):
            y = t.layer(x, mask=t.mask, transpose_bias=reverse)
        with torch.autocast("cpu", enabled=bwd):
            gradients = torch.autograd.grad(y, [x, *t.leaves], t.dy)
        return y.detach(), *gradients

    def test_baseline_and_regrouping(self):
        import torch

        t = self.t
        for rev, fwd, bwd in (
            (False, False, False),
            (True, True, False),
            (False, True, True),
            (True, False, True),
        ):
            with self.subTest(rev=rev, fwd=fwd, bwd=bwd):
                original = self.run_layer(rev, fwd, bwd)
                rng = torch.get_rng_state()
                with order.Order() as audit, ExitStack() as stack:
                    for key in "zqkvg":
                        module = getattr(
                            t.layer if key == "z" else t.layer.mha, "linear_" + key
                        )

                        def watch(module, args, result, name=key):
                            audit.observe(name, args[0], result)

                        stack.callback(module.register_forward_hook(watch).remove)
                    watched = self.run_layer(rev, fwd, bwd)
                    proof = audit.compare(watched[1])
                    self.assertEqual(proof["order"], "gvkqz")
                    self.assertEqual(proof["elements"], 8192)
                    self.assertGreater(proof["regrouped_differences"], 0)
                    with self.assertRaises(ValueError):
                        audit.compare(-watched[1])
                self.assertFalse(audit.values)
                self.assertIsNone(audit.source)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                for a, b in zip(original, watched, strict=True):
                    self.assertTrue(
                        torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                    )

    def test_detached_or_reused(self):
        import torch

        x = self.t.x.detach().requires_grad_()
        y = self.t.layer.mha.linear_q(x)
        with order.Order() as audit:
            with self.assertRaises(ValueError):
                audit.observe("q", x, y.detach())
            with self.assertRaises(ValueError):
                order.edge(x + x, x)
            audit.observe("q", x, y)
            with self.assertRaises(ValueError):
                audit.observe("q", x, y)
            with self.assertRaises(ValueError):
                audit.compare(torch.zeros_like(x))
        # Closing before backward must remove the gradient hook too.
        torch.autograd.grad(y, x, self.t.dy)
        self.assertFalse(audit.values)
        with self.assertRaises(ValueError):
            audit.observe("k", x, y)
