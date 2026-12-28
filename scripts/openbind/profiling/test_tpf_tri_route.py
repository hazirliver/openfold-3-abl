"""Offline receipts, synthetic routing and CPU replay of the installed ABI."""

import inspect
import json
import unittest
from collections import Counter
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import tpf_tri_route as route


def example(recycles=1, mode="shadow"):
    f = 104 * (recycles + 2)
    checks = f if mode == "shadow" else 0
    return dict(
        version=1,
        crop=768,
        recycles=recycles,
        joint=int(mode == "joint"),
        shadow=int(mode == "shadow"),
        forward=f,
        outgoing=f // 2,
        backward=104,
        stock64_forward=16 * (recycles + 2),
        stock64_outgoing=8 * (recycles + 2),
        stock64_backward=16,
        joint_forward=f if mode == "joint" else 0,
        checked_forward=checks,
        input_tensors=12 * checks,
        output_tensors=checks,
        saved_tensors=21 * checks,
        rng_checks=checks,
    )


class Proof(unittest.TestCase):
    def test_schedule(self):
        for mode in route.MODES:
            rows = [
                route.validate(json.loads(json.dumps(example(r, mode))), mode=mode)
                for r in (1, 3, 1, 2, 1)
            ] * 8
            self.assertEqual(sum(r["forward"] for r in rows), 14976)
            self.assertEqual(sum(r["stock64_forward"] for r in rows), 2304)
            self.assertEqual(sum(r["backward"] for r in rows), 4160)
            self.assertEqual(sum(r["stock64_backward"] for r in rows), 640)

    def test_reject(self):
        for mode in route.MODES:
            row = example(mode=mode)
            for k, v in row.items():
                for x in (True, float(v), v + 1):
                    with (
                        self.subTest(k=k, mode=mode, x=x),
                        self.assertRaises(ValueError),
                    ):
                        route.validate(row | {k: x}, mode=mode)
            for other in (*route.MODES, 0, "other"):
                if mode != other:
                    with self.assertRaises(ValueError):
                        route.validate(row, mode=other)
        for row in ({}, None, example(-1), example(4), example() | {"extra": 1}):
            with self.assertRaises(ValueError):
                route.validate(row)
        for crop in (384, 768.0):
            with self.assertRaises(ValueError):
                route.install(None, None, None, crop=crop)


@unittest.skipUnless(find_spec("torch"), "Torch unavailable")
class Native(unittest.TestCase):
    def setUp(self):
        import torch

        self.t = torch
        self.device = torch.device("cpu")
        self.n = 4
        self.calls = Counter()
        self.last = {}
        self.stock, self.candidate = self.modules(False), self.modules(True)
        self.stock.trimul_gate_split_bwd = self.backward
        self.adapter = SimpleNamespace(
            _trimul_forward_impl=self.forward, _get_ext=lambda: self.stock
        )
        self.enterContext(torch.no_grad())

    def modules(self, trial):
        def project(z, *args):
            rows, w = z.shape
            self.calls[trial, "in", w] += 1
            ab = z.new_zeros((w, rows))
            stat = self.t.zeros(rows)
            return (
                ab,
                ab.clone(),
                z.clone(),
                stat,
                stat.clone(),
                z.clone() if args[-1] else z.new_empty(0, w),
            )

        def output(x, wz, gate, *args):
            w, rows = x.shape
            self.calls[trial, "out", w] += 1
            out = self.last[trial] = gate.clone()
            stat = self.t.zeros(rows if args[-1] else 0)
            return (
                out,
                x.clone() if args[-1] else x.new_empty(0, rows),
                stat,
                stat.clone(),
            )

        return SimpleNamespace(trimul_in_fwd=project, trimul_out_fwd=output)

    def inputs(self, width=128):
        t, n = self.t, self.n
        return (
            t.zeros(1, n, n, width, dtype=t.bfloat16),
            t.ones(1, n, n),
            *(t.zeros(width, width) for _ in range(6)),
            *(t.ones(width) for _ in range(4)),
        )

    def forward(self, ext, *args):
        z, mask, *_ = args
        w = z.shape[-1]
        flags = (1, self.n**2, w, w, args[-1])
        a, b, g, m, r, ln = ext.trimul_in_fwd(
            z.view(-1, w), *args[2:7], mask.view(-1), *args[8:10], *flags
        )
        x = a.view(w, self.n, self.n).clone()
        out, xln, m2, r2 = ext.trimul_out_fwd(
            x.flatten(1), args[7], g, *args[10:12], *flags
        )
        saved = (z, mask, ln, g, a, b, x, xln, m, r, m2, r2, *args[2:9], args[10], out)
        return out.view_as(z), saved, (1, self.n, w, w, args[-2]), z.shape, z.dtype

    def backward(self, *args):
        self.calls["backward", args[-1]] += 1
        return args[8].fill_(3)

    def bwd_inputs(self, values):
        z, mask, *_ = values
        w = z.shape[-1]
        rows = self.n**2
        return (
            z.view(rows, w),
            *values[2:6],
            mask.view(-1),
            z.new_zeros(w, rows),
            z.new_zeros(w, rows),
            z.new_zeros(rows, w * 5),
            1,
            rows,
            w,
            w,
        )

    def attach(self, mode="shadow", adapter=None):
        probe = route._Probe(
            self.t,
            self.device,
            self.n,
            adapter or self.adapter,
            self.stock,
            self.candidate,
            mode,
        )
        self.addCleanup(probe.remove)
        return probe

    def call(self, *args):
        return self.adapter._trimul_forward_impl(self.stock, *args)

    def draw(self, mode, recycles):
        for w, sites in ((128, 104), (64, 16)):
            values = self.inputs(w)
            flags = mode == "joint" and w == 128
            for i in range(sites * (recycles + 2)):
                result = self.call(*values, bool(i % 2), bool(i % 3))
                self.assertIs(result[1][-1], self.last[flags])
            args = self.bwd_inputs(values)
            for _ in range(sites):
                self.assertIs(self.stock.trimul_gate_split_bwd(*args), args[8])
            self.assertTrue((args[8] == 3).all())

    def test_draws(self):
        original = self.adapter._trimul_forward_impl
        for mode in route.MODES:
            probe = self.attach(mode)
            with patch.object(route, "_scope") as scope:
                if mode == "shadow":
                    self.draw(mode, 0)
                    proofs = [probe.close()]
                else:
                    proofs = []
                    with (
                        patch.object(route, "_compare", side_effect=AssertionError),
                        patch.object(
                            route, "_unchanged_rng", side_effect=AssertionError
                        ),
                    ):
                        for r in (0, 1):
                            self.draw(mode, r)
                            proofs.append(probe.receipt(r))
                        self.assertIsNone(probe.close())
                scope.assert_called_with(self.n, mode)
            for r, proof in enumerate(proofs):
                self.assertEqual(proof.pop("crop"), self.n)
                proof["crop"] = 768
                self.assertEqual(route.validate(proof, mode=mode), example(r, mode))
            for key in ("in", "out"):
                self.assertEqual(self.calls[True, key, 64], 0)
                self.assertEqual(
                    self.calls[True, key, 128],
                    {"original": 0, "shadow": 208, "joint": 520}[mode],
                )
                self.assertEqual(
                    self.calls[False, key, 128],
                    {"original": 520, "shadow": 208, "joint": 0}[mode],
                )
            self.calls.clear()
            self.assertIs(self.adapter._trimul_forward_impl, original)
            self.assertEqual(self.stock.trimul_gate_split_bwd, self.backward)

    def test_bad_layout(self):
        t = self.t
        args = (*self.inputs(), True, False)
        for i, x in (
            (0, args[0].float()),
            (0, args[0].transpose(1, 2)),
            (0, self.inputs(32)[0]),
            (0, args[0][:, :2]),
            (1, args[1].clone().requires_grad_()),
            (2, args[3]),
            (2, args[2].t()),
            (2, t.empty(128, 128, device="meta")),
            (9, t.zeros(129)[1:]),
            (10, t.zeros(64)),
            (12, 1),
            (13, None),
        ):
            probe = self.attach("joint")
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.call(*args[:i], x, *args[i + 1 :])
            self.assertTrue(probe.failed)
            probe.remove()
        probe = self.attach()
        with self.assertRaises(ValueError):
            self.adapter._trimul_forward_impl(self.candidate, *args)
        probe.remove()
        probe = self.attach()
        with self.assertRaises(ValueError):
            self.stock.trimul_gate_split_bwd(*self.bwd_inputs(args)[:-1], 64)
        self.assertFalse(self.calls)

    def test_shadow_failures(self):
        t = self.t
        args = (*self.inputs(), True, True)
        state = t.get_rng_state()
        for fault in ("signed_zero", "saved", "nan", "data", "version", "rng", "error"):
            original = self.candidate.trimul_in_fwd

            def corrupt(*v, fault=fault, original=original):
                result = original(*v)
                if fault == "signed_zero":
                    result[2].fill_(-0.0)
                elif fault == "saved":
                    result[4].add_(1)
                elif fault == "nan":
                    result[5].fill_(float("nan"))
                elif fault == "data":
                    v[0].data.add_(1)
                elif fault == "version":
                    v[0].add_(0)
                elif fault == "rng":
                    t.rand(1)
                else:
                    raise RuntimeError("abort")
                return result

            with patch.object(self.candidate, "trimul_in_fwd", corrupt):
                probe = self.attach()
                with (
                    self.subTest(fault=fault),
                    self.assertRaises(RuntimeError if fault == "error" else ValueError),
                ):
                    self.call(*args)
                self.assertTrue(t.equal(state, t.get_rng_state()))
                self.assertTrue((args[0] == 0).all())
                with self.assertRaises(ValueError):
                    probe.close()
        inf = t.full((1,), float("inf"))
        with self.assertRaises(ValueError):
            route._compare(t, inf, inf, "bad")

    def test_incomplete(self):
        probe = self.attach()
        with self.assertRaises(ValueError):
            probe.close()
        probe = self.attach()
        self.stock.trimul_gate_split_bwd = self.backward
        with self.assertRaisesRegex(ValueError, "hooks"):
            probe.close()
        probe = self.attach()
        with (
            patch.object(route, "_stream", side_effect=[0, 1]),
            self.assertRaisesRegex(ValueError, "stock stream"),
        ):
            self.call(*self.inputs(), False, True)
        probe.remove()
        with patch.object(self.stock, route.BACKWARD, lambda *v: v[8].clone()):
            probe = self.attach()
            with self.assertRaisesRegex(ValueError, "d_proj5"):
                self.stock.trimul_gate_split_bwd(*self.bwd_inputs(self.inputs()))
            probe.remove()

    @unittest.skipUnless(find_spec("turbopairformer"), "TPF wheel unavailable")
    def test_install_reuses_wheel(self):
        from turbopairformer import _aot_runtime as runtime
        from turbopairformer import _trimul as op
        from turbopairformer import trimul_cuda as loader
        from turbopairformer._ext import _turbopairformer_trimul_sm90a as stock

        t = self.t
        model = SimpleNamespace(training=True, _turbo_backend="turbo")
        forward = op._trimul_forward_impl
        backward = stock.trimul_gate_split_bwd
        enter = self.candidate.trimul_in_fwd
        leave = self.candidate.trimul_out_fwd
        enter.__name__ = "trimul_in_fwd"
        leave.__name__ = "trimul_out_fwd"
        pair = (
            SimpleNamespace(trimul_in_fwd=enter),
            SimpleNamespace(trimul_out_fwd=leave),
        )
        route._verify_wheel.cache_clear()
        self.addCleanup(route._verify_wheel.cache_clear)
        with (
            patch.object(op, "_ext", None),
            patch.object(loader, "_EXTENSION", None),
            patch.object(runtime, "load_extension_module", return_value=stock) as load,
            patch.object(t.cuda, "get_device_capability", return_value=(9, 0)),
            patch.object(
                t.cuda, "get_device_name", return_value="NVIDIA H100 80GB HBM3"
            ),
            patch.object(t.cuda, "current_device", return_value=0),
            patch.object(t, "get_float32_matmul_precision", return_value="high"),
            patch.object(
                route,
                "isbuiltin",
                lambda fn: inspect.isbuiltin(fn) or fn in (enter, leave),
            ),
        ):
            for mode in route.MODES:
                probe = route.install(model, *pair, mode=mode)
                try:
                    self.assertIsNot(op._trimul_forward_impl, forward)
                    self.assertIsNot(stock.trimul_gate_split_bwd, backward)
                    with self.assertRaises(ValueError):
                        route.install(model, *pair, mode=mode)
                finally:
                    probe.remove()
                self.assertIs(op._trimul_forward_impl, forward)
                self.assertIs(stock.trimul_gate_split_bwd, backward)
            load.assert_called_once()
        self.assertEqual(route._verify_wheel.cache_info().misses, 1)

    @unittest.skipUnless(find_spec("turbopairformer"), "TPF wheel unavailable")
    def test_wheel(self):
        from torch.utils.checkpoint import checkpoint
        from turbopairformer import _trimul as op

        # Exercise the installed packing, checkpoint and backward control flow
        # using temporary CPU kernels for the two CUDA-only custom operators.
        t, stock = self.t, self.stock
        stock.sig_mul_bwd_out = lambda out, *a: out.clone()
        stock.transpose_ln_bwd = lambda x, dx, n, h, b, g, *a: (
            x.view(h, n, n),
            g.clone(),
            g.clone(),
        )
        stock.ln_bwd_dx = lambda z, *a: z.clone()
        stock.ln_bwd_dgb = lambda z, dx, r, c, *a: (t.zeros(c), t.zeros(c))
        inputs = tuple(v.requires_grad_(i != 1) for i, v in enumerate(self.inputs()))
        mm = t.mm

        def run(*v):
            return op._run_supported_trimul_tensors(*v, True)

        with (
            t.library._scoped_library("turbopairformer", "IMPL", "CPU") as lib,
            patch.object(op, "_ext", stock),
            patch.object(
                op, "_trimul_wgrad_fixed", lambda e, d, z: d.float().t() @ z.float()
            ),
            patch.object(t, "mm", lambda x, y, out_dtype: mm(x.float(), y.float())),
        ):
            lib.impl("_trimul_fwd_v1", op._trimul_fwd_v1._init_fn)
            lib.impl("_trimul_bwd_v1", op._trimul_bwd_v1._init_fn)
            for mode in route.MODES:
                probe = self.attach(mode, op)
                self.assertFalse(run(*inputs).requires_grad)
                with t.enable_grad():
                    result = checkpoint(run, *inputs, use_reentrant=False)
                    grads = t.autograd.grad(
                        result, (inputs[0], *inputs[2:]), t.ones_like(result)
                    )
                self.assertEqual(len(grads), 11)
                self.assertEqual(probe.counts["forward"], 3)
                self.assertEqual(probe.counts["backward"], 1)
                self.assertEqual(
                    probe.counts["checked_forward"], 3 * (mode == "shadow")
                )
                probe.remove()
