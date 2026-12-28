"""Receipt and CPU tests of the ordered additions diagnostic."""

import ast
import hashlib
import json
import unittest
import warnings
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import verify_bias_adds as probe

SOURCE = Path(__file__).parents[3] / "openfold3/core/model/primitives/attention.py"


def example(rank=0, step=201):
    return dict(
        version=1,
        crop=768,
        rank=rank,
        step=step,
        forward=24,
        recompute=24,
        first=1,
        rotating=2 + ((step - 201) * 8 + rank) % 23,
        logits=2,
        outputs=2,
        upstream=2,
        score_grads=2,
        input_grads=6,
        bias_grads=2,
        rng_checks=2,
        strided_upstream=2,
        strided_score_grads=0,
        strided_input_grads=0,
        strided_bias_grads=0,
    )


class ReceiptTests(unittest.TestCase):
    def test_sources(self):
        for path, digest in (
            (SOURCE, probe._ATTENTION),
            (Path(probe.adds.__file__), probe._ADDS),
            (Path(probe.adds.layout.__file__), probe._LAYOUT),
        ):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)

    def test_all_positions(self):
        seen = set()
        for rank in range(8):
            for step in range(201, 206):
                row = json.loads(json.dumps(example(rank, step)))
                self.assertIs(probe.validate(row, rank=rank, step=step), row)
                self.assertIs(probe.validate(row), row)
                seen.update((row["first"], row["rotating"]))
        self.assertEqual(seen, set(range(1, 25)))

    def test_invalid(self):
        row = example()
        for key in row:
            with self.assertRaises(ValueError):
                probe.validate({k: v for k, v in row.items() if k != key})
            with self.assertRaises(ValueError):
                probe.validate(dict(row, **{key: True}))
            with self.assertRaises(ValueError):
                probe.validate(dict(row, **{key: -1}))
        for bad in (
            dict(rotating=3),
            dict(extra=0),
            dict(forward=23),
            dict(recompute=25),
            dict(strided_input_grads=7),
            dict(strided_score_grads=3),
            dict(step=206),
            dict(rank=8),
            dict(upstream=1),
            dict(strided_bias_grads=3),
        ):
            with self.assertRaises(ValueError):
                probe.validate(dict(row, **bad))
        for bad in (dict(crop=384), dict(rank=1), dict(step=202), dict(rank=False)):
            with self.assertRaises(ValueError):
                probe.validate(row, **bad)


@unittest.skipUnless(find_spec("torch"), "Needs PyTorch")
class CaptureTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        # Use the real two stock functions without importing any model dependencies.
        tree = ast.parse(SOURCE.read_text())
        tree.body = [
            fn
            for fn in tree.body
            if isinstance(fn, ast.FunctionDef)
            and fn.name in ("_attention", "softmax_no_cast")
        ]
        self.module = ModuleType("cpu_fixture")
        self.module.torch = torch
        self.module.deepspeed_is_installed = False
        exec(compile(tree, "<stock>", "exec"), vars(self.module))
        self.original = self.module._attention
        self.softmax = self.module.softmax_no_cast
        self.enterContext(warnings.catch_warnings())
        warnings.filterwarnings("ignore", message=".*[Cc][Uu][Dd][Aa].*")
        gen = torch.Generator().manual_seed(19)
        self.inputs = tuple(
            torch.randn(1, 3, 13, 4, 8, generator=gen, requires_grad=True)
            for _ in range(3)
        ) + (torch.randn(1, 1, 13, 13, 4, generator=gen, requires_grad=True),)
        self.mask = torch.zeros(1, 1, 1, 1, 13)
        self.mask[..., -2:] = -1e9
        self.dy = torch.randn(1, 3, 13, 4, 8, generator=gen).transpose(-2, -3)

    def tracker(self):
        return self.enterContext(
            probe._Tracker(self.module, self.torch.device("cpu"), 2, 203)
        )

    def attention(self, q, k, v, z):
        # Emulate independent projection outputs including trivial singleton strides.
        q, k, v = [(t * 1.0).transpose(-2, -3) for t in (q, k, v)]
        q /= 8**0.5
        bias = (z * 1.0).permute(0, 1, 4, 2, 3)
        bias = bias.as_strided(bias.shape, (0, 1, *bias.stride()[2:]))
        return self.module._attention(
            q, k, v, [self.mask, bias], use_high_precision=True
        )

    def backward(self, n=24):
        from torch.utils.checkpoint import checkpoint

        outputs = tuple(
            checkpoint(self.attention, *self.inputs, use_reentrant=False)
            for _ in range(n)
        )
        grads = self.torch.autograd.grad(outputs, self.inputs, (self.dy,) * n)
        return (*outputs, *grads)

    def test_stock_checkpoint_and_upstream(self):
        torch = self.torch
        expected = self.backward()
        before = torch.get_rng_state()
        tracker = self.tracker()
        with torch.no_grad():
            self.attention(*self.inputs)
        actual = self.backward()
        for x, y in zip(expected, actual, strict=True):
            probe._equal(x.detach(), y, "CPU parity")
        for sample in tracker.samples.values():
            probe._equal(self.dy, sample.grads["upstream"], "live upstream")
            for t in (
                *sample.args,
                sample.output,
                sample.logits,
                *sample.grads.values(),
            ):
                self.assertFalse(t.requires_grad)
                self.assertIsNone(t.grad_fn)
        with patch.object(probe.adds, "_ordered", wraps=probe.adds._ordered) as calls:
            row = tracker.close()
            self.assertEqual(calls.call_count, 2)
        self.assertEqual(row["strided_upstream"], 2)
        self.assertEqual(probe.validate(row, rank=2, step=203), row)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        self.assertIs(self.module._attention, self.original)
        self.assertIs(self.module.softmax_no_cast, self.softmax)
        self.assertFalse(tracker.samples or tracker.handles)
        with self.assertRaises(ValueError):
            tracker.close()

    def test_reject_corrupt_sample(self):
        for field in ("logits", "output", "q", "k", "v", "scores", "bias", "upstream"):
            with self.subTest(field=field):
                tracker = self.tracker()
                self.backward()
                sample = tracker.samples[1]
                if field in ("output", "logits"):
                    getattr(sample, field).zero_()
                else:
                    sample.grads[field].zero_()
                with self.assertRaises(ValueError):
                    tracker.close()
                self.assertIs(self.module._attention, self.original)

    def test_strides_zero_and_finiteness(self):
        torch = self.torch
        x = torch.ones(3, 5).T
        x[1, 1] = -0.0
        y = x.clone()
        probe._equal(x, y, "strided")
        y[1, 1] = 0.0
        for a, b in ((x, y), (x, x.contiguous()), (x / 0.0, x / 0.0)):
            with self.assertRaises(ValueError):
                probe._equal(a, b, "strided")

    def test_abort_and_counts(self):
        with self.assertRaises(ValueError):
            probe.install(SimpleNamespace(training=False), rank=2, step=203)
        tracker = self.tracker()
        with self.assertRaises(ValueError):
            self.tracker()
        self.backward(n=23)
        with self.assertRaises(ValueError):
            tracker.close()
        tracker.remove()
        self.assertIs(self.module._attention, self.original)
        tracker = self.tracker()
        self.mask = self.mask.double()
        with self.assertRaisesRegex(ValueError, "mask"):
            self.attention(*self.inputs)
        tracker.remove()
        self.mask = self.mask.float()
        with (
            self.assertRaisesRegex(RuntimeError, "interrupted"),
            patch.object(
                self.module, "softmax_no_cast", side_effect=RuntimeError("interrupted")
            ),
            self.tracker() as tracker,
        ):
            self.attention(*self.inputs)
        self.assertFalse(tracker.samples or tracker.handles)
        self.assertIs(self.module._attention, self.original)
        self.assertIs(self.module.softmax_no_cast, self.softmax)
