"""Timed gate coverage checks with no numerical shadow in the worker."""

import unittest
from unittest.mock import patch

from scripts.openbind.profiling import gate_fast as fast
from scripts.openbind.profiling import gate_trial as trial
from scripts.openbind.profiling import test_gate_trial as fixture


def example(recycles=1):
    return dict(
        version=1,
        crop=768,
        blocks=52,
        recycles=recycles,
        no_grad=52 * recycles,
        forward=52,
        recompute=52,
        backward=52,
        fused_calls=52 * (recycles + 2),
        grad_dense=52,
    )


class Receipt(unittest.TestCase):
    def test_schema(self):
        for r in range(4):
            proof = example(r)
            self.assertIs(fast.validate(proof), proof)
        for k, v in example().items():
            for invalid in (True, float(v), v - 1):
                with self.subTest(field=k), self.assertRaises(ValueError):
                    fast.validate(example() | {k: invalid})
        for row in (
            fixture.example(),
            example(-1),
            example(4),
            example() | {"unknown": 1},
        ):
            with self.assertRaises(ValueError):
                fast.validate(row)
        with self.assertRaises(ValueError):
            fast.validate(example() | {"crop": 3}, crop=3)
        with self.assertRaises(ValueError):
            trial.validate(example())


@unittest.skipUnless(fixture.HAS_RUNTIME, "Requires local PyTorch and Triton")
class Timing(fixture.Harness, unittest.TestCase):
    scope = fast._Timing

    def test_no_shadow(self):
        import torch

        # Only the stock half of parity() should call the SiLU module.
        actual = torch.nn.SiLU.forward
        native = []

        def observe(module, x):
            native.append(x.numel())
            return actual(module, x)

        def forbidden(*args):
            raise AssertionError("Diagnostic work inside timing loop")

        with (
            patch.object(torch.nn.SiLU, "forward", observe),
            patch.object(trial, "_same", forbidden),
            patch.object(trial, "_rng", forbidden),
            patch.object(trial, "_bridge", forbidden),
        ):
            self.parity(example, 3)
        self.assertEqual(native, [4608] * (5 * 52))

    def test_zero_recycles(self):
        self.parity(example, 0)

    def test_release(self):
        self.check_release()

    def test_abort_before_backward(self):
        import torch

        tracker = self.attach()
        with torch.autocast("cpu", torch.bfloat16):
            y = self.transition(self.x, self.layers[0])
        tracker.remove()
        self.restored()
        torch.autograd.grad(y, self.x, self.dy)
        self.assertEqual(self.calls, dict(forward=1, backward=1))
        self.assertFalse(tracker.counts["grad_dense"])
        with self.assertRaises(ValueError):
            tracker.close()

    def test_reject_direct_and_wrong_dy(self):
        import torch
        from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

        tracker = self.attach()
        with torch.autocast("cpu", torch.bfloat16):
            y = self.transition(self.x, self.layers[0])
        with self.assertRaisesRegex(ValueError, "backward order"):
            torch.autograd.grad(y, self.x, self.dy)
        tracker.remove()
        tracker = self.attach()
        with torch.autocast("cpu", torch.bfloat16), set_checkpoint_early_stop(False):
            y = checkpoint(self.layers[0], self.x, use_reentrant=False)
        with self.assertRaisesRegex(ValueError, "contiguous BF16"):
            torch.autograd.grad(y, self.x, torch.randn_like(y).transpose(1, 2))
        tracker.remove()
        self.restored()

    def test_no_stock_fallback(self):
        import torch

        tracker = self.attach()
        with (
            patch.object(
                self.op, "gate_bf16", lambda a, b: torch.nn.functional.silu(a) * b
            ),
            torch.autocast("cpu", torch.bfloat16),
            self.assertRaisesRegex(ValueError, "autograd route"),
        ):
            self.transition(self.x, self.layers[0])
        tracker.remove()
        self.restored()


if __name__ == "__main__":
    unittest.main()
