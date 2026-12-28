"""Offline SDPA receipt checks and tiny non-reentrant checkpoint probes."""

import importlib.util
import json
import unittest
from functools import wraps
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import verify_bias_sdpa as probe


def example(rank=2):
    return [
        dict(
            rank=rank,
            step=step,
            forward=24,
            recompute=24,
            efficient=48,
            sampled=1,
            vjp_forward=1,
            vjp_backward=1,
            rng_equal=1,
            relative_l2=dict.fromkeys(probe.TENSORS, 0.002),
            max_abs=dict.fromkeys(probe.TENSORS, 0.1),
        )
        for step in range(201, 206)
    ]


class ReceiptTests(unittest.TestCase):
    def test_numeric_only(self):
        rows = json.loads(json.dumps(example()))
        probe.validate(rows, 2)
        for bad in (rows[:-1], rows[::-1], rows + rows, (), None):
            with self.assertRaises(ValueError):
                probe.validate(bad, 2)
        for rank in (False, 8, 1, -1):
            with self.assertRaises(ValueError):
                probe.validate(rows, rank)
        for key in (*rows[0], "private"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                probe.validate([dict(rows[0], **{key: False}), *rows[1:]], 2)

    def test_errors(self):
        for name in probe.TENSORS:
            for key, value in (
                ("relative_l2", 0.00200001),
                ("relative_l2", float("inf")),
                ("relative_l2", -0.01),
                ("max_abs", float("nan")),
                ("max_abs", False),
                ("max_abs", 0.0),
            ):
                rows = example()
                rows[4][key][name] = value
                with self.subTest(name=name, key=key), self.assertRaises(ValueError):
                    probe.validate(rows, 2)
        rows = example()
        del rows[2]["max_abs"]["bias"]
        with self.assertRaises(ValueError):
            probe.validate(rows, 2)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Needs PyTorch")
class PrecisionTests(unittest.TestCase):
    def test_nested_fp32(self):
        import torch

        module = SimpleNamespace(_shared_sdpa_layout=lambda *args: True)
        args = (SimpleNamespace(is_cuda=True),)
        with (
            patch.object(torch, "is_autocast_enabled", return_value=True),
            patch.object(torch, "get_float32_matmul_precision", return_value="high"),
            patch.object(
                torch, "get_autocast_dtype", return_value=torch.float32
            ) as dtype,
        ):
            probe._inputs(module, args)
            dtype.return_value = torch.bfloat16
            with self.assertRaises(ValueError):
                probe._inputs(module, args)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Needs PyTorch")
class ObserverTests(unittest.TestCase):
    def setUp(self):
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(295)
        self.module = SimpleNamespace()
        self.completed = 0

        def efficient(q, k, v, mask, bias):
            self.assertFalse(torch.is_autocast_enabled("cpu"))
            extra = (bias.contiguous() + mask).squeeze(0).expand(q.shape[1], -1, -1, -1)
            with sdpa_kernel(SDPBackend.MATH):
                result = torch.nn.functional.scaled_dot_product_attention(
                    q.squeeze(0),
                    k.squeeze(0),
                    v.squeeze(0),
                    extra,
                    dropout_p=0.0,
                    scale=1.0,
                )
            self.completed += 1
            return result.unsqueeze(0)

        def stock(q, k, v, biases, *, use_high_precision, training):
            self.assertTrue(use_high_precision)
            self.assertFalse(training or torch.is_autocast_enabled("cpu"))
            self.assertTrue(all(t.is_leaf for t in (q, k, v, biases[1])))
            scores = torch.einsum("...qc,...kc->...qk", q, k)
            for b in biases:
                scores += b
            return torch.einsum("...qk,...kc->...qc", scores.softmax(-1), v)

        @wraps(stock)
        def counted(*args, **kwargs):
            self.fail(
                "Detached reference replay entered the trainer's dispatch counter"
            )

        self.module._attention = counted
        self.module._efficient_sdpa = self.original = efficient
        self.observer = probe.Observer(self.module, 2)
        self.addCleanup(self.observer.remove)
        self.inputs = tuple(
            torch.randn(1, 3, 5, 2, 4, requires_grad=True).transpose(-2, -3)
            for _ in range(3)
        ) + (
            torch.tensor([0.0, 0.0, 0.0, 0.0, -1e9]).view(1, 1, 1, 1, 5),
            torch.randn(1, 1, 5, 5, 2, requires_grad=True).permute(0, 1, 4, 2, 3),
        )
        self.ops = (
            torch.ops.aten._safe_softmax.default,
            torch.ops.aten._softmax_backward_data.default,
        )
        self.enterContext(patch.object(probe, "_ops", return_value=self.ops))

    def test_checkpoint_and_independent_replays(self):
        import torch
        from torch.utils.checkpoint import checkpoint

        before = torch.get_rng_state()
        active = [x for x in self.inputs if x.requires_grad]
        control = self.original(*self.inputs)
        grads = torch.autograd.grad(control.sum(), active)
        rows = []
        with patch.object(probe, "_inputs") as guard:
            for step in range(201, 206):
                start = self.completed
                results = [
                    checkpoint(
                        self.module._efficient_sdpa, *self.inputs, use_reentrant=False
                    )
                    for _ in range(24)
                ]
                self.assertTrue(torch.equal(results[0], control))
                sample, live = self.observer.sample
                for x, y in zip(
                    (*sample, live), (*self.inputs, results[0]), strict=True
                ):
                    self.assertFalse(x.requires_grad)
                    self.assertIsNone(x.grad_fn)
                    self.assertNotEqual(x.data_ptr(), y.data_ptr())
                    self.assertTrue(torch.equal(x, y))
                actual = torch.autograd.grad(sum(y.sum() for y in results), active)
                for a, b in zip(actual, grads, strict=True):
                    torch.testing.assert_close(a, 24 * b)
                self.assertEqual(self.observer.recompute, 24)
                # Some recomputes stop inside the helper before it returns.
                self.assertLess(self.completed - start, 48)
                with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
                    rows.append(self.observer.finish_step(step))
                self.assertIsNone(self.observer.sample)
            self.assertEqual(guard.call_count, 5 * 48)
        probe.validate(rows, 2)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        self.assertEqual(rows[0]["max_abs"], rows[-1]["max_abs"])
        self.assertTrue(all(x.grad is None for x in active if x.is_leaf))
        with self.assertRaises(ValueError):
            self.observer.finish_step(206)

    def test_guard_removal_and_missing_recompute(self):
        import torch

        with self.assertRaises(ValueError):
            probe.Observer(self.module, 3)
        with self.assertRaises(ValueError):
            self.module._efficient_sdpa(*self.inputs)
        with patch.object(probe, "_inputs"):
            with torch.no_grad(), self.assertRaises(ValueError):
                self.module._efficient_sdpa(*self.inputs)
            self.module._efficient_sdpa(*self.inputs)
            with self.assertRaises(ValueError):
                self.observer.finish_step(201)
        self.observer.remove()
        self.observer.remove()
        self.assertIsNone(self.observer.sample)
        self.assertIs(self.module._efficient_sdpa, self.original)

    def test_backend_wrong_live_output_and_rng(self):
        import torch

        with patch.object(probe, "_inputs"):
            self.module._efficient_sdpa(*self.inputs)
        sample = self.observer.sample
        stock = self.module._attention.__wrapped__
        before = torch.get_rng_state()
        for pair in ((None, self.ops[1]), (self.ops[0], None)):
            with (
                patch.object(probe, "_ops", return_value=pair),
                self.assertRaises(ValueError),
            ):
                probe._compare(sample, self.original, stock)

        def bad(*args):
            torch.rand(1)
            return self.original(*args)

        with self.assertRaises(ValueError):
            probe._compare(sample, bad, stock)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        sample[1].zero_()
        with self.assertRaises(ValueError):
            probe._compare(sample, self.original, stock)

    def test_gradient_only_change(self):
        with patch.object(probe, "_inputs"):
            self.module._efficient_sdpa(*self.inputs)

        def wrong_backward(*args):
            y = self.original(*args)
            return y + (y - y.detach())

        changes = probe._compare(
            self.observer.sample, wrong_backward, self.module._attention.__wrapped__
        )
        self.assertLess(changes["relative_l2"]["output"], probe.LIMIT)
        for name in ("query", "key", "value", "bias"):
            self.assertGreater(changes["relative_l2"][name], 0.9)
        rows = example()
        rows[0].update(changes)
        with self.assertRaises(ValueError):
            probe.validate(rows, 2)
