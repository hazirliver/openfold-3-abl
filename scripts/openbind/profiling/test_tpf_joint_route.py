"""Stdlib receipts and CPU-only ABI tests for the isolated H100 probe."""

import json
import unittest
from collections import Counter
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import tpf_joint_route as route


def example(recycles=1):
    forward = 104 * (recycles + 2)
    return dict(
        version=1,
        crop=768,
        recycles=recycles,
        forward=forward,
        backward=104,
        stock16_forward=16 * (recycles + 2),
        stock16_backward=16,
        checked_forward=forward,
        checked_backward=104,
        rng_checks=forward + 104,
        forward_tensors=3 * forward,
        backward_tensors=416,
    )


class Proof(unittest.TestCase):
    def test_schedule(self):
        rows = [
            route.validate(json.loads(json.dumps(example(r)))) for r in (1, 3, 1, 2, 1)
        ] * 8
        self.assertEqual(sum(r["forward"] for r in rows), 14976)
        self.assertEqual(sum(r["backward"] for r in rows), 4160)
        self.assertEqual(sum(r["stock16_forward"] for r in rows), 2304)
        self.assertEqual(sum(r["stock16_backward"] for r in rows), 640)

    def test_unverified(self):
        for k, v in example().items():
            for bad in (float(v), True, v + 1):
                with self.subTest(key=k, value=bad), self.assertRaises(ValueError):
                    route.validate(example() | {k: bad})
        for row in (None, {}, example(-1), example(4), example() | {"extra": 1}):
            with self.assertRaises(ValueError):
                route.validate(row)
        with self.assertRaises(ValueError):
            route.install(crop=384)
        with self.assertRaises(ValueError):
            route.validate(example(), 768.0)


@unittest.skipUnless(find_spec("torch"), "Torch unavailable")
class Native(unittest.TestCase):
    def setUp(self):
        import torch

        self.t = torch
        self.device = torch.device("cpu")
        self.calls = Counter()
        self.pending = None
        self.stock, self.candidate = self.modules(False), self.modules(True)
        self.enterContext(torch.no_grad())

    def modules(self, candidate):
        def native(backward, args):
            d = args[0].shape[-1]
            self.calls[(candidate, backward, d)] += 1
            inputs, end, stop = (8, 12, 16) if backward else (5, 8, 8)
            if candidate:
                self.assertEqual(d, 32)
                for old, new in zip(self.pending[:inputs], args[:inputs], strict=True):
                    self.assertIs(old, new)
                for old, new in zip(
                    self.pending[inputs:stop], args[inputs:stop], strict=True
                ):
                    self.assertIsNot(old, new)
                    self.assertTrue(self.t.isnan(new).all())
                self.assertEqual(args[stop:], self.pending[stop:])
                self.pending = None
            elif d == 32:
                self.assertIsNone(self.pending)
                self.pending = args
            for i in range(inputs, end):
                args[i].fill_(i - inputs)

        return (
            SimpleNamespace(
                **{
                    route.FORWARD: lambda *a: native(False, a),
                    route.PLAIN: lambda *a: self.fail("non-shadow dispatch"),
                }
            ),
            SimpleNamespace(**{route.BACKWARD: lambda *a: native(True, a)}),
        )

    def attach(self, n=4):
        probe = route._Probe(self.t, self.device, n, self.stock, self.candidate)
        self.addCleanup(probe.remove)
        return probe

    def args(self, backward, d=32, n=4):
        t = self.t
        q, k, v = t.zeros((3, 1, n, 4, n, d), dtype=t.bfloat16).unbind()
        out = t.zeros((1, n, n, 4, d), dtype=t.bfloat16)
        stats = t.zeros(q.shape[:-1], dtype=t.float32)
        mask = t.zeros((1, n, 1, 1, n), dtype=t.float32)
        bias = t.zeros((1, 1, 4, n, n), dtype=t.bfloat16)
        if not backward:
            return q, k, v, mask, bias, out, stats, out.clone()
        return (
            q,
            k,
            v,
            out,
            stats.flatten(),
            stats.clone().flatten(),
            mask,
            bias,
            q.clone(),
            k.clone(),
            v.clone(),
            bias.float(),
            t.zeros(56 * 4 * n * n, dtype=t.bfloat16),
            t.zeros((n // 64, n, 4, n, d), dtype=t.bfloat16),
            t.empty(0),
            t.empty(0),
            n,
            56,
            1,
        )

    def test_coverage_and_cleanup(self):
        originals = [vars(m).copy() for m in self.stock]
        probe = self.attach()
        for backward, attr in enumerate((route.FORWARD, route.BACKWARD)):
            op = getattr(self.stock[backward], attr)
            for width, times in ((32, 104), (16, 16)):
                args = self.args(backward, width)
                times *= 1 if backward else 3
                for _ in range(times):
                    self.assertIsNone(op(*args))
                self.assertEqual(self.calls[(False, backward, width)], times)
                self.assertEqual(
                    self.calls[(True, backward, width)], times if width == 32 else 0
                )
                self.assertTrue(
                    (args[11 if backward else 7] == (3 if backward else 2)).all()
                )
        self.assertIsNone(self.pending)
        # Only the external token count differs for the small CPU fixture.
        with patch.object(route, "_crop", side_effect=lambda n: self.assertEqual(n, 4)):
            self.assertEqual(probe.close(), example() | {"crop": 4})
        self.assertEqual(originals, [vars(m) for m in self.stock])
        with self.assertRaises(ValueError):
            probe.close()
        probe.remove()

    def test_rejected_before_launch(self):
        for backward, name in enumerate((route.FORWARD, route.BACKWARD)):
            args = self.args(backward)
            cases = [
                {0: args[0].float()},
                {0: args[0].transpose(1, 3)},
                {0: args[1]},
                {2: args[2][..., :8]},
                {
                    3: self.t.empty(args[3].numel() + 1, dtype=args[3].dtype)[
                        1:
                    ].view_as(args[3])
                },
                {7: args[7].float()},
            ]
            if backward:
                cases.extend([{16: 2}, {17: 55}, {18: True}, {12: args[12][:-1]}])
            for mutate in cases:
                probe = self.attach()
                with self.assertRaises(ValueError):
                    getattr(self.stock[backward], name)(
                        *(mutate.get(i, t) for i, t in enumerate(args))
                    )
                probe.remove()
        self.assertFalse(self.calls)

    def test_mismatch(self):
        t = self.t
        for backward, name in enumerate((route.FORWARD, route.BACKWARD)):
            for failure in ("zero", "nan", "mutation", "rng", "abort"):
                original = getattr(self.candidate[backward], name)

                def corrupt(
                    *args, original=original, failure=failure, backward=backward
                ):
                    original(*args)
                    if failure == "zero":
                        args[8 if backward else 5].fill_(-0.0)
                    elif failure == "nan":
                        args[11 if backward else 7].fill_(float("nan"))
                    elif failure == "mutation":
                        args[0].add_(1)
                    elif failure == "rng":
                        t.rand(1)
                    else:
                        raise RuntimeError("abort")

                with patch.object(self.candidate[backward], name, corrupt):
                    probe = self.attach()
                    rng = t.get_rng_state()
                    with (
                        self.subTest(failure=failure),
                        self.assertRaises(
                            RuntimeError if failure == "abort" else ValueError
                        ),
                    ):
                        getattr(self.stock[backward], name)(*self.args(backward))
                    self.assertTrue(t.equal(rng, t.get_rng_state()))
                    self.assertTrue(probe.failed)
                    with self.assertRaises(ValueError):
                        probe.close()

    def test_missing_or_changed_route(self):
        old = getattr(self.stock[0], route.FORWARD)
        probe = self.attach()
        with self.assertRaises(ValueError):
            getattr(self.stock[0], route.PLAIN)()
        probe.remove()
        probe = self.attach()
        with self.assertRaises(ValueError):
            probe.close()
        probe = self.attach()
        setattr(self.stock[0], route.FORWARD, old)
        with self.assertRaisesRegex(ValueError, "hooks"):
            probe.close()
        self.assertIs(getattr(self.stock[0], route.FORWARD), old)

    def test_stream_and_finite(self):
        t = self.t
        nonfinite = t.tensor([float("inf")])
        with self.assertRaises(ValueError):
            route._compare(t, nonfinite, nonfinite, "inf")
        probe = self.attach()
        with (
            patch.object(route, "_stream", side_effect=[0, 1]),
            self.assertRaisesRegex(ValueError, "stock stream"),
        ):
            getattr(self.stock[0], route.FORWARD)(*self.args(False))
        self.assertEqual(probe.counts["checked_forward"], 0)

    @unittest.skipUnless(find_spec("turbopairformer"), "TPF wheel unavailable")
    def test_installed_wheel(self):
        from turbopairformer import _triangle_attention as adapter
        from turbopairformer import triangle_dq_dbias as sr

        def binary(label):
            module = ModuleType(label)
            (path,) = (Path(adapter.__file__).parent / "_ext").glob(
                f"*_{label}_sm90a*.so"
            )
            module.__file__ = path
            return module

        route._verify_wheel(
            adapter, sr, binary("forward"), binary("delta"), binary("dq_dbias")
        )
        for width in (16, 32):
            plan = sr.sr_workspace_plan(768, 4, width, outer=768, batch=1)
            self.assertEqual(
                (
                    plan.query_span,
                    plan.resident_leaves,
                    plan.batch_chunk,
                    plan.query_stripes,
                    plan.elements,
                ),
                (768, 56, 1, 1, 56 * 4 * 768**2),
            )

    @unittest.skipUnless(find_spec("turbopairformer"), "TPF wheel unavailable")
    def test_wheel_checkpoint(self):
        from torch.utils.checkpoint import checkpoint
        from turbopairformer import _triangle_attention as adapter
        from turbopairformer import triangle_dq_dbias as sr

        # Exercise the wheel's real autograd, delta call and SR argument
        # preparation. Use a single key block and the production slab count.
        t, n = self.t, 64
        probe = self.attach(n)
        delta = SimpleNamespace(
            turbopairformer_triangle_delta_shadow_out=lambda dy, y, shadow, dst: (
                dst.zero_()
            )
        )
        plan = SimpleNamespace(
            elements=56 * 4 * n * n,
            query_stripes=1,
            query_span=n,
            resident_leaves=56,
            batch_chunk=1,
        )

        def attention(q, k, v, bias):
            return adapter._TurboPairFormerTriangleAttention.apply(
                q, k, v, mask, bias.detach(), bias, (1,), (1,)
            )

        q, k, v, mask, bias = self.args(False, n=n)[:5]
        inputs = tuple(x.clone().requires_grad_() for x in (q, k, v, bias))
        with (
            patch.object(t.cuda, "device", nullcontext),
            patch.object(adapter, "distributed_execution_flag", return_value=True),
            patch.object(adapter, "_forward_extension", return_value=self.stock[0]),
            patch.object(adapter, "_delta_extension", return_value=delta),
            patch.object(sr, "load_extension", return_value=self.stock[1]),
            patch.object(sr, "sr_workspace_plan", return_value=plan),
        ):
            self.assertFalse(attention(*inputs).requires_grad)
            with t.enable_grad():
                out = checkpoint(attention, *inputs, use_reentrant=False)
                grads = t.autograd.grad(out, inputs, t.ones_like(out))
        for i, g in enumerate(grads):
            self.assertTrue((g == i).all())
        self.assertEqual(probe.counts["checked_forward"], 3)
        self.assertEqual(probe.counts["checked_backward"], 1)
        self.assertEqual(probe.counts["rng_checks"], 4)
