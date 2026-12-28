"""Offline receipt and small CPU checkpoint tests for captured attention VJPs."""

import json
import unittest
from collections import Counter
from functools import wraps
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import verify_sdpa_upstream as probe


def example(rank=2):
    return [
        dict(
            rank=rank,
            step=step,
            forward=24,
            recompute=24,
            efficient=48,
            sampled=2,
            vjp_forward=2,
            vjp_backward=2,
            rng_equal=1,
            samples=[
                dict(
                    position=p,
                    dy_l2=float(p),
                    output_equal=1,
                    relative_l2=dict.fromkeys(probe.TENSORS, 0.002),
                    max_abs=dict.fromkeys(probe.TENSORS, 0.1),
                )
                for p in probe.positions(rank, step)
            ],
        )
        for step in range(201, 206)
    ]


class ReceiptTests(unittest.TestCase):
    def test_rotation_and_numeric_only(self):
        counts = Counter()
        for rank in range(8):
            rows = json.loads(json.dumps(example(rank)))
            probe.validate(rows, rank)
            for i, row in enumerate(rows):
                first, later = row["samples"]
                self.assertEqual(first["position"], 1)
                self.assertEqual(later["position"], 2 + (i * 8 + rank) % 23)
                counts[later["position"]] += 1
        self.assertEqual(set(counts), set(range(2, 25)))
        self.assertEqual(Counter(counts.values()), {1: 6, 2: 17})

    def test_reject_incomplete_and_misassigned(self):
        rows = example()
        for bad in (rows[:-1], rows[::-1], rows + rows, (), None):
            with self.assertRaises(ValueError):
                probe.validate(bad, 2)
        for rank in (True, 8, -1, 3):
            with self.assertRaises(ValueError):
                probe.validate(rows, rank)
        for key in (*rows[0], "extra"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                probe.validate([dict(rows[0], **{key: False}), *rows[1:]], 2)
        first, later = rows[0]["samples"]
        for bad in ([first], [first, first], [later, first], [first, later, later]):
            with self.assertRaises(ValueError):
                probe.validate([dict(rows[0], samples=bad), *rows[1:]], 2)

    def test_per_sample_errors_and_norm(self):
        for index in (0, 1):
            for bad in (
                dict(dy_l2=0.0),
                dict(dy_l2=float("nan")),
                dict(dy_l2=float("inf")),
                dict(dy_l2=True),
                dict(output_equal=0),
                dict(position=True),
                dict(max_abs={}),
                dict(relative_l2={}),
                dict(extra="private"),
            ):
                rows = example()
                rows[3]["samples"][index].update(bad)
                with self.assertRaises(ValueError):
                    probe.validate(rows, 2)
            for name in probe.TENSORS:
                rows = example()
                sample = rows[3]["samples"][index]
                sample["relative_l2"][name] = 0.00201
                with self.assertRaisesRegex(
                    ValueError,
                    f"rank 2 step 204 position {sample['position']} {name} "
                    r"relative L2 0\.00201",
                ):
                    probe.validate(rows, 2)
                sample["relative_l2"][name] = 0.0
                with self.assertRaises(ValueError):
                    probe.validate(rows, 2)
                sample["max_abs"][name] = 0.0
                probe.validate(rows, 2)


@unittest.skipUnless(find_spec("torch"), "Needs PyTorch")
class UpstreamTests(unittest.TestCase):
    def setUp(self):
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(820)
        self.completed = 0
        self.stock_dy = []

        def efficient(q, k, v, mask, bias):
            self.assertFalse(torch.is_autocast_enabled("cpu"))
            extra = (bias.contiguous() + mask).squeeze(0).expand(q.shape[1], -1, -1, -1)
            with sdpa_kernel(SDPBackend.MATH):
                y = torch.nn.functional.scaled_dot_product_attention(
                    q.squeeze(0),
                    k.squeeze(0),
                    v.squeeze(0),
                    extra,
                    dropout_p=0.0,
                    scale=1.0,
                )
            self.completed += 1
            return y.unsqueeze(0)

        def stock(q, k, v, biases, *, use_high_precision, training):
            self.assertTrue(use_high_precision)
            self.assertFalse(training or torch.is_autocast_enabled("cpu"))
            self.assertTrue(all(t.is_leaf for t in (q, k, v, biases[1])))
            scores = torch.einsum("...qc,...kc->...qk", q, k)
            for b in biases:
                scores += b
            y = torch.einsum("...qk,...kc->...qc", scores.softmax(-1), v)
            y.register_hook(self.stock_dy.append)
            return y

        @wraps(stock)
        def counted(*args, **kwargs):
            self.fail("Replay entered first-step dispatch instrumentation")

        self.original, self.stock = efficient, stock
        self.module = SimpleNamespace(_attention=counted, _efficient_sdpa=efficient)
        with patch.object(probe, "import_module", return_value=self.module):
            self.obs = probe.install(2)
        self.addCleanup(self.obs.remove)
        self.inputs = tuple(
            torch.randn(1, 3, 5, 2, 4, requires_grad=True).transpose(-2, -3)
            for _ in range(3)
        ) + (
            torch.tensor([0.0, 0.0, 0.0, 0.0, -1e9]).view(1, 1, 1, 1, 5),
            torch.randn(1, 1, 5, 5, 2, requires_grad=True).permute(0, 1, 4, 2, 3),
        )
        self.active = [x for x in self.inputs if x.requires_grad]
        self.ops = (
            torch.ops.aten._safe_softmax.default,
            torch.ops.aten._softmax_backward_data.default,
        )
        self.enterContext(patch.object(probe.base, "_ops", return_value=self.ops))

    def test_checkpoint_captures_exact_incoming_values(self):
        import torch
        from torch.utils.checkpoint import checkpoint

        dy = [torch.randn_like(self.inputs[0]) * (p + 1) for p in range(24)]
        originals = [x.clone() for x in dy]
        before = torch.get_rng_state()
        control = [self.original(*self.inputs) for _ in range(24)]
        expected = torch.autograd.grad(control, self.active, dy)
        rows = []
        with patch.object(probe.base, "_inputs") as guard:
            for step in range(201, 206):
                start = self.completed
                ys = [
                    checkpoint(
                        self.module._efficient_sdpa, *self.inputs, use_reentrant=False
                    )
                    for _ in range(24)
                ]
                self.assertEqual(len(self.obs.handles), 2)
                selected = probe.positions(2, step)
                self.assertEqual(tuple(self.obs.samples), selected)
                actual = torch.autograd.grad(ys, self.active, dy)
                for x, y in zip(expected, actual, strict=True):
                    self.assertTrue(torch.equal(x, y))
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(originals, dy)))
                self.assertEqual(self.obs.recompute, 24)
                self.assertLess(self.completed - start, 48)
                for p, sample in self.obs.samples.items():
                    for x, y in zip(
                        (*sample.args, sample.live, sample.dy),
                        (*self.inputs, ys[p - 1], dy[p - 1]),
                        strict=True,
                    ):
                        self.assertIsNone(x.grad_fn)
                        self.assertFalse(x.requires_grad)
                        self.assertTrue(torch.equal(x, y))
                        self.assertNotEqual(x.data_ptr(), y.data_ptr())
                with (
                    torch.no_grad(),
                    torch.autocast("cpu", dtype=torch.bfloat16),
                    patch.object(torch, "randn", side_effect=AssertionError),
                ):
                    row = self.obs.finish_step(step)
                self.assertEqual(self.obs.handles, [])
                self.assertEqual(self.obs.samples, {})
                self.assertEqual(len(self.stock_dy), 2)
                for stats, upstream in zip(row["samples"], self.stock_dy, strict=True):
                    self.assertTrue(torch.equal(upstream, dy[stats["position"] - 1]))
                    self.assertEqual(
                        stats["dy_l2"],
                        torch.linalg.vector_norm(upstream.double()).item(),
                    )
                self.stock_dy.clear()
                rows.append(row)
            self.assertEqual(guard.call_count, 5 * 48)
        probe.validate(rows, 2)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        with self.assertRaises(ValueError):
            self.obs.finish_step(206)

    def test_guards_and_abort_cleanup(self):
        import torch

        with self.assertRaises(ValueError):
            probe.Observer(self.module, 2)
        with self.assertRaises(ValueError):
            self.module._efficient_sdpa(*self.inputs)
        with patch.object(probe.base, "_inputs"):
            with torch.no_grad(), self.assertRaises(ValueError):
                self.module._efficient_sdpa(*self.inputs)
            y = self.module._efficient_sdpa(*self.inputs)
        sample = self.obs.samples[1]
        self.obs.remove()
        self.obs.remove()
        self.assertIs(self.module._efficient_sdpa, self.original)
        torch.autograd.grad(y.sum(), self.active)
        self.assertIsNone(sample.dy)
        self.assertFalse(self.obs.samples or self.obs.handles)
        with self.assertRaises(ValueError):
            self.obs.finish_step(201)

    def test_missing_duplicate_and_invalid_upstream(self):
        import torch

        with patch.object(probe.base, "_inputs"):
            y = self.module._efficient_sdpa(*self.inputs)
        sample = self.obs.samples[1]
        with self.assertRaises(ValueError):
            probe._compare(sample, self.original, self.stock)
        torch.autograd.grad(y.sum(), self.active, retain_graph=True)
        with self.assertRaises(ValueError):
            torch.autograd.grad(y.sum(), self.active)
        for value in (0.0, float("inf"), float("nan")):
            sample.dy.fill_(value)
            with self.assertRaisesRegex(ValueError, "upstream L2"):
                probe._compare(sample, self.original, self.stock)

    def test_backend_live_replay_rng_and_gradient_drift(self):
        import torch

        with patch.object(probe.base, "_inputs"):
            y = self.module._efficient_sdpa(*self.inputs)
        torch.autograd.grad(y.sum(), self.active)
        sample = self.obs.samples[1]
        before = torch.get_rng_state()
        for ops in ((None, self.ops[1]), (self.ops[0], None)):
            with (
                patch.object(probe.base, "_ops", return_value=ops),
                self.assertRaises(ValueError),
            ):
                probe._compare(sample, self.original, self.stock)

        def stochastic(*args):
            torch.rand(1)
            return self.original(*args)

        with self.assertRaises(ValueError):
            probe._compare(sample, stochastic, self.stock)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

        def incorrect(*args):
            y = self.original(*args)
            return y + (y - y.detach())

        stats, _, _ = probe._compare(sample, incorrect, self.stock)
        rows = example()
        rows[0]["samples"][0].update(stats)
        with self.assertRaisesRegex(ValueError, "position 1 query relative"):
            probe.validate(rows, 2)
        sample.live.zero_()
        with self.assertRaises(ValueError):
            probe._compare(sample, self.original, self.stock)


if __name__ == "__main__":
    unittest.main()
