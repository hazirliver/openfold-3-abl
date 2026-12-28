"""Synthetic CPU and offline SM90 tests for the isolated output gate."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(
    all(importlib.util.find_spec(m) for m in ("torch", "triton", "gemmi")),
    "Requires PyTorch, Triton and the project runtime",
)
class OutputGateTest(unittest.TestCase):
    def test_contract(self):
        import torch

        from scripts.openbind.profiling import output_gate as op

        config = next(iter(op.CONFIGS))
        for name in (1, None, [], "unknown"):
            with self.assertRaisesRegex(ValueError, "tile"):
                op.options(name)
        with torch.device("meta"):
            x, o, y = (
                torch.empty(1, 768, 768, 128, dtype=torch.bfloat16) for _ in range(3)
            )
            w = torch.empty(128, 128)
        with torch.enable_grad(), self.assertRaisesRegex(ValueError, "no-grad"):
            op.launch(x, o, w.bfloat16(), y, config)
        with torch.no_grad():
            with self.assertRaisesRegex(ValueError, "H100"):
                op.project(x, o, w)
            for args in (
                (x[0], o[0], w),
                (x, o.float(), w),
                (x.transpose(1, 2), o, w),
                (x, o, w.bfloat16()),
                (x, o, w.T),
                (x, o, w._neg_view()),
                (x, o, w[:, :64]),
            ):
                with self.assertRaises(ValueError):
                    op.project(*args)
            with self.assertRaisesRegex(ValueError, "detached"):
                op.launch(x, o, w.bfloat16(), y.requires_grad_(), config)
        x, o = (torch.empty(1, 16, 16, 128, dtype=torch.bfloat16) for _ in range(2))
        w = torch.empty(128, 128)
        with patch.object(op, "_device"), patch.object(op, "SIZE", 16), torch.no_grad():
            with self.assertRaisesRegex(ValueError, "independent"):
                op.reference(x, x, w)
            with self.assertRaisesRegex(ValueError, "independent"):
                op.launch(x, o, w.bfloat16(), x, config)
            with self.assertRaisesRegex(ValueError, "independent"):
                op.launch(x, o, w.bfloat16(), torch.empty_like(x), config, gate=o)
            with self.assertRaisesRegex(ValueError, "vectors"):
                op.vector(x, o)
            with self.assertRaisesRegex(ValueError, "vectors"):
                op.vector(x.flatten()[:0], o.flatten()[:0])
            with self.assertRaisesRegex(ValueError, "aligned"):
                op.vector(x.flatten()[1:], o.flatten()[1:])

    def test_autograd(self):
        """Use CPU substitutes for launches, exercising the native VJP and saves."""
        import torch
        from torch.utils.checkpoint import checkpoint

        from scripts.openbind.profiling import output_gate as op

        size = 16
        gen = torch.Generator().manual_seed(42)
        x, o, dy = (
            torch.randn(1, size, size, 128, generator=gen).bfloat16() for _ in range(3)
        )
        w = torch.randn(128, 128, generator=gen) / 8
        args = tuple(t.requires_grad_() for t in (x, o, w))
        copies = tuple(t.detach().clone() for t in (*args, dy))
        calls = []

        def point(a, o, out, gate):
            calls.append(gate is not None)
            s = torch.sigmoid(a)
            if gate is not None:
                gate.copy_(s)
            out.copy_(o * s)

        def project(x, o, w, out, config, gate):
            self.assertEqual(w.dtype, torch.bfloat16)
            point(torch.nn.functional.linear(x, w), o, out, gate)

        def run(f, mode):
            with torch.set_grad_enabled(mode != "no_grad"), torch.autocast("cpu"):
                if mode == "checkpoint":
                    y = checkpoint(f, *args, use_reentrant=False)
                else:
                    y = f(*args)
            return (y,) if mode == "no_grad" else (y, *torch.autograd.grad(y, args, dy))

        state = torch.get_rng_state()
        with (
            patch.object(op, "SIZE", size),
            patch.object(op, "_device"),
            patch.object(op, "_launch", project),
            patch.object(op, "_launch_point", point),
        ):
            for mode, saves in (
                ("no_grad", [False]),
                ("plain", [True]),
                ("checkpoint", [True, True]),
            ):
                reference = run(op.reference, mode)
                for f in (op.pointwise, op.project):
                    calls.clear()
                    result = run(f, mode)
                    self.assertEqual(calls, saves)
                    for a, b in zip(reference, result, strict=True):
                        self.assertEqual((a.dtype, a.stride()), (b.dtype, b.stride()))
                        self.assertTrue(
                            torch.equal(a.view(torch.int16), b.view(torch.int16))
                        )
            self.assertEqual(result[-1].dtype, torch.float32)
            y = op.project(*args)
            with self.assertRaisesRegex(ValueError, "contiguous"):
                torch.autograd.grad(y, args, dy.transpose(1, 2))
            a = x.detach().flatten().requires_grad_()
            b = o.detach().flatten().requires_grad_()
            grad = dy.flatten()
            y = op.vector(a, b)
            ref = b * torch.sigmoid(a)
            self.assertTrue(torch.equal(y, ref))
            for f, g in zip(
                torch.autograd.grad(y, (a, b), grad),
                torch.autograd.grad(ref, (a, b), grad),
                strict=True,
            ):
                self.assertTrue(torch.equal(f.view(torch.int16), g.view(torch.int16)))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for t, c in zip((*args, dy), copies, strict=True):
            self.assertTrue(torch.equal(t, c))

    def test_interpreter(self):
        import triton

        if not triton.__version__.startswith("3.6."):
            self.skipTest("Interpreter adapters target Triton 3.6")
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "from scripts.openbind.profiling.test_output_gate "
                "import rehearsal; rehearsal()",
            ],
            cwd=Path(__file__).resolve().parents[3],
            env=dict(
                os.environ,
                TRITON_INTERPRET="1",
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
            ),
            check=True,
            timeout=90,
        )

    def test_offline_sm90(self):
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        from scripts.openbind.profiling import output_gate as op

        if (
            not triton.__version__.startswith("3.6.")
            or os.environ.get("TRITON_INTERPRET") == "1"
        ):
            self.skipTest("Offline SM90 checks target Triton 3.6")
        dump = Path(triton.__file__).parent / "backends/nvidia/bin/cuobjdump"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, TRITON_CACHE_DIR=tmp),
        ):
            for name in (*op.CONFIGS, "point"):
                for save in (False, True):
                    projection = name in op.CONFIGS
                    if projection:
                        kw, flags = op.options(name)
                        fn, ptrs = op._project, "XOWYG"
                        m, n, k, warps, _ = op.CONFIGS[name]
                        self.assertEqual((768**2 % m, 128 % n, k), (0, 0, 128))
                        lanes = m * n // (32 * warps)
                    else:
                        kw = dict(SIZE=65280, BLOCK=op._BLOCK)
                        flags = dict(num_warps=4, **op._FLAGS)
                        fn, ptrs, lanes = op._point, "AOYG", op._BLOCK // 128
                    kw["SAVE"] = save
                    source = ASTSource(
                        fn,
                        signature=dict.fromkeys(ptrs, "*bf16")
                        | dict.fromkeys(kw, "constexpr"),
                        constexprs=kw,
                        attrs={
                            (i,): [["tt.divisibility", 16]] for i in range(len(ptrs))
                        },
                    )
                    result = triton.compile(
                        source, target=GPUTarget("cuda", 90, 32), options=flags
                    )
                    self.assertTrue(result.asm["cubin"])
                    ptx = result.asm["ptx"]
                    meta = op.metadata(
                        SimpleNamespace(
                            n_regs=1,
                            n_spills=0,
                            asm=result.asm,
                            metadata=result.metadata,
                        )
                    )
                    self.assertEqual(meta["ptx_wgmma"], 8 if projection else 0)
                    self.assertEqual(ptx.count("div.rn.f32"), lanes)
                    if projection:
                        self.assertEqual(meta["shared_bytes"], 2 * k * (m + n))
                        self.assertEqual(
                            ptx.count("st.global.v4.b32"), lanes // 8 * (1 + save)
                        )
                    for bad in ("atom.", "tf32", "ld.local", "st.local"):
                        self.assertNotIn(bad, ptx)
                    if dump.is_file():
                        cubin = Path(tmp) / "gate.cubin"
                        cubin.write_bytes(result.asm["cubin"])
                        sass = subprocess.check_output(
                            [str(dump), "-sass", str(cubin)], text=True
                        )
                        self.assertEqual(sass.count("HGMMA"), meta["ptx_wgmma"])
                        self.assertEqual(sass.count("MUFU.EX2"), lanes)
                        for bad in ("LDL", "STL"):
                            self.assertNotIn(bad, sass)


def rehearsal():
    """Check kernel storage, operand order and rounding with CPU dot/exp adapters."""
    import numpy as np
    import torch
    import triton.runtime.interpreter as interpreter

    from scripts.openbind.profiling import output_gate as op

    convert = interpreter._convert_float
    tl = op.tl

    def widen(data):
        return (data.astype(np.uint32) << 16).view(np.float32)

    def cast(data, src, dst, mode):
        if src == tl.float32 and dst == tl.bfloat16:
            return torch.from_numpy(data).bfloat16().view(torch.uint16).numpy()
        if src == tl.bfloat16 and dst == tl.float32:
            return widen(data)
        return convert(data, src, dst, mode)

    def dot(builder, a, b, acc, precision, max_num_imprecise_acc):
        assert a.dtype == b.dtype == tl.bfloat16 and acc.dtype == tl.float32
        return interpreter.TensorHandle(
            widen(a.data) @ widen(b.data) + acc.data, tl.float32
        )

    def cpu_exp(builder, arg):
        return builder.unary_op(arg, lambda data: torch.from_numpy(data).exp().numpy())

    size = 16
    gen = torch.Generator().manual_seed(42)
    x, o = (
        torch.randint(-16, 17, (1, size, size, 128), generator=gen).bfloat16() / 16
        for _ in range(2)
    )
    w = torch.randint(-16, 17, (128, 128), generator=gen).bfloat16() / 64
    raw = x.float() @ w.float().T
    a = raw.bfloat16()
    s = (1 / (1 + torch.exp(-a.float()))).bfloat16()
    ref = o * s
    assert not torch.equal((o.float() * torch.sigmoid(a.float())).bfloat16(), ref)
    assert not torch.equal(o * torch.sigmoid(raw).bfloat16(), ref)
    with (
        torch.no_grad(),
        patch.object(op, "SIZE", size),
        patch.object(op, "_device"),
        patch.object(op, "libdevice", tl),
        patch.object(interpreter, "_convert_float", cast),
        patch.object(interpreter.InterpreterBuilder, "create_exp", cpu_exp),
        patch.object(interpreter.InterpreterBuilder, "create_dot", dot),
    ):
        for save in (False, True):
            for name in (*op.CONFIGS, "point"):
                y = torch.full_like(ref, float("nan"))
                gate = torch.full_like(y, float("nan")) if save else None
                if name in op.CONFIGS:
                    op.launch(x, o, w, y, name, gate=gate)
                else:
                    op._launch_point(a, o, y, gate)
                assert torch.equal(y.view(torch.int16), ref.view(torch.int16)), (
                    name,
                    save,
                )
                if save:
                    assert torch.equal(gate.view(torch.int16), s.view(torch.int16)), (
                        name
                    )
        count = 1111
        y = op.vector(a.flatten()[:count], o.flatten()[:count])
        assert torch.equal(y, ref.flatten()[:count])


if __name__ == "__main__":
    unittest.main()
