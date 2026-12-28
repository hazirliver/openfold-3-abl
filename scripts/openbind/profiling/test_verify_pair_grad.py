"""CPU-only autograd and receipt checks. No Triton, GPU or training snapshot."""

import importlib.util
import json
import os
import sys
import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import verify_pair_grad as verify


def receipts(first_only=False):
    layouts = {
        "dense/dense": 100,
        "dense/transposed": 4,
        "transposed/dense": 52,
        "transposed/transposed": 0,
    }
    sampled = {k: int(v > 0) for k, v in layouts.items()}
    checked = 3 if first_only else 156
    return [
        dict(
            rank=7,
            step=i,
            crop=640,
            calls=156,
            first_only=first_only,
            compared=checked,
            layouts=layouts.copy(),
            compared_layouts=(sampled if first_only else layouts).copy(),
            requested=dict(input=155, weight=156, bias=156),
            checked=dict(input=checked - 1, weight=checked, bias=checked),
            finite=True,
            within_tolerance=True,
            relative_l2=dict(input=1e-4, weight=1e-5, bias=1e-5),
            max_abs=dict(input=0.1, weight=0.01, bias=0.02),
        )
        for i in range(201, 206)
    ]


class ReceiptTest(unittest.TestCase):
    def test_complete_or_sampled(self):
        for first_only, expected in ((False, 780), (True, 15)):
            rows = receipts(first_only)
            self.assertEqual(verify.validate(rows, 7, first_only), expected)
            for invalid in (rows[:4], rows[::-1], rows + rows[:1]):
                with self.assertRaises(ValueError):
                    verify.validate(invalid, 7, first_only)
            with self.assertRaises(ValueError):
                verify.validate(rows, 7, not first_only)
            rows[2]["compared_layouts"]["dense/dense"] -= 1
            with self.assertRaises(ValueError):
                verify.validate(rows, 7, first_only)

    def test_reject_bad_fields(self):
        valid = receipts()[0]
        for key, value in (
            ("rank", 3),
            ("step", 204),
            ("crop", 384),
            ("calls", 155),
            ("compared", 155),
            ("first_only", 0),
            ("finite", False),
            ("within_tolerance", False),
            ("layouts", {**valid["layouts"], "other": 0}),
            (
                "layouts",
                {**valid["layouts"], "dense/dense": 99, "transposed/dense": 53},
            ),
            ("requested", dict(input=155, weight=True, bias=156)),
            ("checked", dict(input=154, weight=156, bias=156)),
            ("relative_l2", dict(input=1.01e-4, weight=0, bias=0)),
            ("relative_l2", dict(input=0, weight=1.01e-5, bias=0)),
            ("relative_l2", dict(input=0, weight=0, bias=float("nan"))),
            ("max_abs", dict(input=None, weight=0, bias=0)),
            ("max_abs", dict(input=0, weight=float("inf"), bias=0)),
            ("max_abs", dict(input=0, weight=0, bias=-1)),
        ):
            rows = receipts()
            rows[-1][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                verify.validate(rows, 7)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires CPU PyTorch")
class WorkerTest(unittest.TestCase):
    def setUp(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.calls = []
        self.change = lambda result: result

        def backward(ctx, dy):
            x, weight, bias, mean, rstd = ctx.saved_tensors
            dx, dw, db = torch.ops.aten.native_layer_norm_backward.default(
                dy.float().contiguous(),
                x.float().contiguous(),
                [128],
                mean,
                rstd,
                weight,
                bias,
                ctx.needs_input_grad[:3],
            )
            return dx.bfloat16() if dx is not None else None, dw, db, None

        class Reference:
            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx, dy):
                self.calls.append(("reference", id(ctx), id(dy)))
                return backward(ctx, dy)

        class Candidate(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, weight, bias, eps):
                y, mean, rstd = torch.native_layer_norm(
                    x.float(), [128], weight, bias, eps
                )
                ctx.save_for_backward(x, weight, bias, mean, rstd)
                return y.bfloat16()

            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx, dy):
                self.calls.append(("candidate", id(ctx), id(dy)))
                return self.change(backward(ctx, dy))

        self.target = Candidate
        self.original = vars(Candidate)["backward"]
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "scripts.openbind.profiling.pair_norm_grad": SimpleNamespace(
                        _PairNormGrad=Candidate
                    ),
                    "scripts.openbind.profiling.pair_norm_bf16": SimpleNamespace(
                        _PairNormBF16=Reference
                    ),
                },
            )
        )
        self.enterContext(patch.dict(os.environ, SLURM_PROCID="7"))
        self.generator = torch.Generator().manual_seed(42)

    def install(self, **options):
        tracker = verify.install(**options)
        self.addCleanup(tracker.remove)
        return tracker

    def tensors(self, swap=False, grad_swap=False):
        import torch

        def pair(transposed):
            x = torch.randn((1, 4, 4, 128), generator=self.generator).bfloat16()
            return x.transpose(1, 2) if transposed else x

        x = pair(swap)
        w = torch.randn(128, generator=self.generator)
        b = torch.randn(128, generator=self.generator)
        return x, w, b, pair(grad_swap)

    def test_checkpoint(self):
        import torch
        from torch.utils.checkpoint import checkpoint

        tracker = self.install()
        with self.assertRaisesRegex(RuntimeError, "already installed"):
            verify.install()
        state = torch.get_rng_state()
        for a, b in product((False, True), repeat=2):
            x, w, bias, dy = self.tensors(a, b)
            variables = (x.requires_grad_(), w.requires_grad_(), bias.requires_grad_())
            y = checkpoint(self.target.apply, *variables, 1e-5, use_reentrant=False)
            actual = torch.autograd.grad(y, variables, dy)
            expected_y = torch.layer_norm(x.float(), [128], w, bias).bfloat16()
            expected = torch.autograd.grad(expected_y, variables, dy)
            for lhs, rhs in zip(actual, expected, strict=True):
                self.assertTrue(torch.equal(lhs, rhs))
            self.assertEqual(self.calls[-2][1:], self.calls[-1][1:])
        row = tracker.finish_step(201)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(row["rank"], 7)
        self.assertEqual(list(row["layouts"].values()), [1] * 4)
        self.assertEqual(row["checked"], dict(input=4, weight=4, bias=4))
        self.assertEqual(row["relative_l2"], dict(input=0, weight=0, bias=0))
        self.assertEqual(row, json.loads(json.dumps(row, allow_nan=False)))
        tracker.remove()
        tracker.remove()
        self.assertIs(vars(self.target)["backward"], self.original)

    def context(self, needs=(True, True, True, False), swap=False):
        import torch

        x, w, b, dy = self.tensors(swap)
        _, mean, rstd = torch.native_layer_norm(x.float(), [128], w, b, 1e-5)
        return SimpleNamespace(
            saved_tensors=(x, w, b, mean, rstd), needs_input_grad=needs
        ), dy

    def test_partial_gradients_and_sampling(self):
        tracker = self.install(first_only=True)
        rows = []
        for step in range(201, 206):
            for swap, mask in (
                (False, (True, False, False, False)),
                (False, (True, True, True, False)),
                (True, (False, True, True, False)),
            ):
                actual = self.target.backward(*self.context(mask, swap))
                self.assertEqual(tuple(v is not None for v in actual), mask)
            rows.append(tracker.finish_step(step))
        self.assertEqual(rows[-1]["checked"], dict(input=1, weight=1, bias=1))
        self.assertEqual(rows[-1]["requested"], dict(input=2, weight=2, bias=2))
        self.assertEqual(rows[0]["compared"], 2)
        self.assertTrue(all(row["within_tolerance"] for row in rows))
        self.assertEqual(sum(c[0] == "reference" for c in self.calls), 10)

    def test_tolerance_miss_preserves_candidate(self):
        import torch

        tracker = self.install(rank=2)
        ctx, dy = self.context()
        expected = self.original.__func__(ctx, dy)[1]
        self.change = lambda result: (result[0], result[1] * 2, *result[2:])
        actual = self.target.backward(ctx, dy)
        self.assertTrue(torch.equal(actual[1], expected * 2))
        self.change = lambda result: result
        self.target.backward(ctx, dy)
        with self.assertRaises(ValueError):
            tracker.finish_step(202)
        row = tracker.finish_step(201)
        self.assertFalse(row["within_tolerance"])
        self.assertEqual(row["relative_l2"]["weight"], 1)
        self.assertEqual(row["max_abs"]["weight"], expected.abs().max().item())
        with self.assertRaises(ValueError):
            tracker.finish_step(202)

    def test_invalid_layout_subset_or_nonfinite(self):
        tracker = self.install(first_only=True)
        ctx, dy = self.context()
        with self.assertRaisesRegex(ValueError, "layout"):
            self.target.backward(ctx, dy[:, :1].expand_as(dy))
        self.change = lambda result: (None, *result[1:])
        with self.assertRaisesRegex(ValueError, "gradient"):
            self.target.backward(ctx, dy)
        self.change = lambda result: result
        self.target.backward(ctx, dy)
        self.change = lambda result: (result[0] * float("nan"), *result[1:])
        self.target.backward(ctx, dy)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            tracker.finish_step(201)
        tracker.remove()
        self.assertIs(vars(self.target)["backward"], self.original)
