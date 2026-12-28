"""CPU replay of all timing branches against the actual stock attention source."""

import hashlib
import unittest
from functools import wraps
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import adds_fast as fast
from scripts.openbind.profiling import test_verify_bias_adds as fixture
from scripts.openbind.profiling import verify_bias_adds as trial


def example(mode="original"):
    row = dict(
        version=1,
        crop=768,
        mode=mode,
        forward=24,
        recompute=24,
        original=0,
        strided=0,
        contiguous=0,
        fused=0,
    )
    row[mode] = 48
    return row


class ReceiptTests(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(fast.MODES, ("original", "strided", "contiguous", "fused"))
        self.assertEqual(
            hashlib.sha256(Path(trial.__file__).read_bytes()).hexdigest(),
            fast._VERIFIER,
        )
        for mode in fast.MODES:
            row = example(mode)
            self.assertIs(fast.validate(row, mode), row)
            for other in fast.MODES:
                if other != mode:
                    with self.assertRaises(ValueError):
                        fast.validate(row, other)
                    with self.assertRaises(ValueError):
                        fast.validate(dict(row, mode=other), other)
            for key in row:
                with self.assertRaises(ValueError):
                    fast.validate(dict(row, **{key: True}), mode)
                with self.assertRaises(ValueError):
                    fast.validate({k: v for k, v in row.items() if k != key}, mode)
            for change in (
                dict(crop=384),
                dict(extra=0),
                dict(recompute=25),
                dict(forward=23),
                {mode: 47},
                {mode: 48.0},
            ):
                with self.assertRaises(ValueError):
                    fast.validate(dict(row, **change), mode)
        with self.assertRaises(ValueError):
            fast.validate(example("new"), "new")


@unittest.skipUnless(find_spec("torch"), "Needs PyTorch")
class TimingTests(unittest.TestCase):
    # Reuse the pinned two-function stock module, small strided inputs, actual
    # non-reentrant checkpoint and incoming gradients from the upstream probe.
    setUp = fixture.CaptureTests.setUp
    attention = fixture.CaptureTests.attention
    backward = fixture.CaptureTests.backward

    def install(self, mode):
        tracker = fast._Timing(self.module, self.torch.device("cpu"), mode)
        self.addCleanup(tracker.remove)
        return tracker

    def test_two_updates_and_first_dispatch(self):
        torch = self.torch
        expected = self.backward()
        before = torch.get_rng_state()
        for mode in fast.MODES:
            with self.subTest(mode=mode):
                tracker = self.install(mode)
                inner, visits = self.module._attention, []

                @wraps(inner)
                def counted(*args, visits=visits, inner=inner, **kwargs):
                    visits.append(1)
                    return inner(*args, **kwargs)

                with (
                    patch.object(self.module, "_attention", counted),
                    patch.object(
                        trial.adds, "_ordered", wraps=trial.adds._ordered
                    ) as kernel,
                    patch.object(
                        torch.Tensor, "register_hook", side_effect=AssertionError
                    ),
                    patch.object(torch.cuda, "synchronize", side_effect=AssertionError),
                ):
                    actual = self.backward()
                    first = tracker.receipt()
                self.assertEqual(kernel.call_count, 48 if mode == "fused" else 0)
                self.assertEqual(len(visits), 48)
                self.assertEqual(first, example(mode))
                second = self.backward()
                self.assertEqual(tracker.receipt(), first)
                self.assertEqual(tracker.updates, 2)
                tracker.close()
                self.assertIs(self.module._attention, self.original)
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                for result in (actual, second):
                    for x, y in zip(expected, result, strict=True):
                        trial._equal(x.detach(), y, "checkpoint parity")

    def direct(self, bias, high):
        torch = self.torch
        q, k, v = [x.transpose(-2, -3) for x in self.inputs[:3]]
        seen = []

        def save(scores, dim):
            probs = self.softmax(scores, dim=dim)
            seen.extend((scores, probs))
            return probs

        with patch.object(self.module, "softmax_no_cast", save):
            out = self.module._attention(
                q, k, v, [self.mask, bias], use_high_precision=high
            )
        grads = torch.autograd.grad(out, (q, k, v, bias, seen[0]), self.dy)
        return tuple(t.detach() for t in (*seen, out, *grads))

    def test_order_logits_output_vjp_and_real_layout(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        torch = self.torch

        class Calls(TorchDispatchMode):
            def __init__(self):
                self.adds = []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func in (torch.ops.aten.add.Tensor, torch.ops.aten.add_.Tensor):
                    self.adds.append(
                        (func == torch.ops.aten.add_.Tensor, args[1].is_contiguous())
                    )
                return func(*args, **(kwargs or {}))

        bias = self.inputs[3].permute(0, 1, 4, 2, 3)
        copies = [x.detach().clone() for x in (*self.inputs, self.mask)]
        for high in (True, False):
            expected = self.direct(bias, high)
            for mode in fast.MODES:
                with self.subTest(mode=mode, high=high):
                    tracker = self.install(mode)
                    with Calls() as events:
                        actual = self.direct(bias, high)
                    tracker.remove()
                    # CPU fused helper executes two ordered out-of-place adds.
                    inplace = mode == "original"
                    self.assertEqual(
                        events.adds, [(inplace, True), (inplace, mode == "contiguous")]
                    )
                    for x, y in zip(expected, actual, strict=True):
                        trial._equal(x, y, "direct parity")
        for x, y in zip(copies, (*self.inputs, self.mask), strict=True):
            trial._equal(x, y, "inputs")

    def test_fallback_and_contract(self):
        torch = self.torch
        with self.assertRaises(ValueError):
            fast.install(SimpleNamespace(training=False), "original")
        with self.assertRaises(ValueError):
            self.install("other")
        q, k, v = [x.transpose(-2, -3) for x in self.inputs[:3]]
        bias = self.inputs[3].permute(0, 1, 4, 2, 3)
        for mode in fast.MODES:
            tracker = self.install(mode)
            with self.assertRaises(ValueError):
                self.install(mode)
            with torch.no_grad():
                self.attention(*self.inputs)
            other = [x[:, :1] for x in (q, k, v)]
            result = self.module._attention(*other, [self.mask])
            trial._equal(
                self.original(*other, [self.mask]).detach(), result, "fallback"
            )
            for invalid in (
                [self.mask],
                [bias, self.mask],
                [self.mask, bias.detach()],
                [self.mask, bias.contiguous()],
                [self.mask.double(), bias],
            ):
                with self.assertRaises(ValueError):
                    self.module._attention(q, k, v, invalid)
            self.assertEqual(tracker.forward + tracker.recompute, 0)
            self.assertFalse(any(tracker.counts.values()))
            tracker.remove()

    def test_partial_or_stale_binding(self):
        tracker = self.install("fused")
        self.backward(n=23)
        with self.assertRaises(ValueError):
            tracker.receipt()
        with self.assertRaises(ValueError):
            tracker.close()
        self.assertIs(self.module._attention, self.original)
        tracker = self.install("original")
        self.backward()
        with (
            patch.object(self.module, "_attention", self.original),
            self.assertRaises(ValueError),
        ):
            tracker.receipt()
        tracker.receipt()
        with self.assertRaises(ValueError):
            tracker.receipt()
        tracker.remove()
        tracker.remove()
        with self.assertRaises(ValueError):
            tracker.close()
