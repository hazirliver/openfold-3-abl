"""Portable layout checks, Triton interpreter rehearsal and offline SM90 build."""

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
    importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
    "Requires PyTorch and Triton",
)
class GateTest(unittest.TestCase):
    def test_constraints(self):
        import torch

        from scripts.openbind.profiling import gate_bf16 as op

        a = torch.empty((768, 768, 512), device="meta", dtype=torch.bfloat16)
        for x in (a, a.unsqueeze(0)):
            with self.assertRaisesRegex(ValueError, "H100"):
                op.gate_bf16(x, x)
        for x in (a[0], a[:1], a[:, :, :256].contiguous(), a.unsqueeze(0).unsqueeze(0)):
            with self.assertRaisesRegex(ValueError, "768"):
                op.gate_bf16(x, x)
        for b in (a.float(), a[:1], a.transpose(0, 1), a[:1].expand_as(a)):
            with self.assertRaisesRegex(ValueError, "BF16"):
                op.gate_bf16(a, b)
        v = torch.empty(17, dtype=torch.bfloat16)
        for x in (v[:0], v.unsqueeze(0), a, a.new_empty(2**31)):
            with self.assertRaisesRegex(ValueError, "vector"):
                op.gate_bf16_vector(x, x)
        for b in (v[:1], v.float(), v.to("meta"), v[:1].expand_as(v), v._neg_view()):
            with self.assertRaisesRegex(ValueError, "BF16"):
                op.gate_bf16_vector(v, b)
        with self.assertRaisesRegex(ValueError, "H100"):
            op.gate_bf16_vector(v, v)

    def test_device_scope(self):
        import torch

        from scripts.openbind.profiling import gate_bf16 as op

        device = torch.device("cuda", 1)
        value = SimpleNamespace(device=device, is_cuda=True)
        self.addCleanup(op._hopper.cache_clear)
        for current, capability, name in (
            (0, (9, 0), "H100"),
            (1, (8, 0), "H100"),
            (1, (9, 0), "H200"),
            (1, (9, 0), "NVIDIA H100 80GB HBM3"),
        ):
            op._hopper.cache_clear()
            with (
                patch.object(torch.cuda, "current_device", return_value=current),
                patch.object(torch.cuda, "get_device_name", return_value=name),
                patch.object(
                    torch.cuda, "get_device_capability", return_value=capability
                ),
            ):
                if name.startswith("NVIDIA"):
                    op._device(value)
                else:
                    with self.assertRaisesRegex(ValueError, "H100"):
                        op._device(value)

    def test_interpreter(self):
        import triton

        if not triton.__version__.startswith("3.6."):
            self.skipTest("Interpreter adapter uses Triton 3.6")
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "from scripts.openbind.profiling.test_gate_bf16 "
                "import rehearsal; rehearsal()",
            ],
            cwd=Path(__file__).resolve().parents[3],
            env=dict(os.environ, TRITON_INTERPRET="1", OMP_NUM_THREADS="1"),
            check=True,
            timeout=60,
        )

    def test_offline_sm90(self):
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        from scripts.openbind.profiling import gate_bf16 as op

        if not triton.__version__.startswith("3.6."):
            self.skipTest("PTX assertions use Triton 3.6")
        with (
            tempfile.TemporaryDirectory() as cache,
            patch.dict(os.environ, TRITON_CACHE_DIR=cache),
        ):
            for kernel, loads, stores in ((op._forward, 2, 1), (op._backward, 3, 2)):
                for n in (768**2 * 512, 65536, 65280, 1031):
                    constants = dict(N=n, BLOCK=op._BLOCK)
                    pointers = kernel.arg_names[:-2]
                    src = ASTSource(
                        kernel,
                        signature=dict.fromkeys(pointers, "*bf16")
                        | dict.fromkeys(constants, "constexpr"),
                        constexprs=constants,
                        attrs={
                            (i,): [["tt.divisibility", 16]]
                            for i in range(len(pointers))
                        },
                    )
                    result = triton.compile(
                        src,
                        target=GPUTarget("cuda", 90, 32),
                        options=op._OPTIONS,
                    )
                    self.assertTrue(result.asm["cubin"])
                    ptx = result.asm["ptx"]
                    for bad in (
                        "atom.",
                        "div.approx",
                        "div.full",
                        "ld.local",
                        "st.local",
                    ):
                        self.assertNotIn(bad, ptx)
                    if n % 8:
                        continue
                    self.assertEqual(ptx.count("ld.global.v4.b32"), loads)
                    self.assertEqual(ptx.count("st.global.v4.b32"), stores)
                    # Eight lanes. Range-reduced expf, including the final
                    # multiply contracted with +1, and the backward FMA.
                    self.assertEqual(ptx.count("fma.rm.f32"), 8)
                    self.assertEqual(ptx.count("fma.rn.f32"), 24 + 8 * stores)
                    self.assertEqual(ptx.count("div.rn.f32"), 8 * stores)
                    self.assertEqual(ptx.count("cvt.rn.bf16x2.f32"), 4 * stores)
                    # SM90 folds FP32 multiplication of widened BF16 values
                    # and the subsequent BF16 cast into a packed operation.
                    self.assertEqual(ptx.count("mul.bf16x2"), 4 * stores)


def rehearsal():
    """Use CPU exp and BF16 conversions only inside the test subprocess."""
    import numpy as np
    import torch
    import triton.runtime.interpreter as interpreter

    from scripts.openbind.profiling import gate_bf16 as op

    original = interpreter._convert_float

    def convert(x, src, dst, mode):
        # The 3.6 interpreter truncates BF16 casts and mishandles subnormals.
        if src == op.tl.float32 and dst == op.tl.bfloat16:
            return torch.from_numpy(x).bfloat16().view(torch.uint16).numpy()
        if src == op.tl.bfloat16 and dst == op.tl.float32:
            return (x.astype(np.uint32) << 16).view(np.float32)
        return original(x, src, dst, mode)

    def cpu_exp(builder, arg):
        # NumPy and PyTorch's CPU exponentials differ at some FP32 boundaries.
        return builder.unary_op(arg, lambda x: torch.from_numpy(x).exp().numpy())

    def cpu_fma(builder, x, y, z):
        # Avoid the interpreter's extra FP32 rounding of the inner product.
        result = x.data.astype(np.float64) * y.data + z.data
        return interpreter.TensorHandle(result.astype(np.float32), z.dtype.scalar)

    def same(x, y):
        return torch.equal(x.view(torch.int16), y.view(torch.int16))

    def compare(a, b, dy):
        inputs = a.requires_grad_(), b.requires_grad_()
        before = [t.clone() for t in (*inputs, dy)]
        state = torch.get_rng_state()
        native = torch.nn.functional.silu(a) * b
        expected = (native, *torch.autograd.grad(native, inputs, dy))
        y = op.gate_bf16_vector(a, b)
        actual = (y, *torch.autograd.grad(y, inputs, dy))
        assert all(same(x, z) for x, z in zip(actual, expected, strict=True))
        assert all(x.is_contiguous() and x.dtype == a.dtype for x in actual)
        assert len({t.untyped_storage().data_ptr() for t in actual}) == 3
        assert all(
            t.untyped_storage().data_ptr() != v.untyped_storage().data_ptr()
            for t in actual
            for v in (*inputs, dy)
        )
        with torch.no_grad():
            assert same(op.gate_bf16_vector(a, b), native)
        assert torch.equal(state, torch.get_rng_state())
        assert all(same(t, v) for t, v in zip((*inputs, dy), before, strict=True))

    torch.random.default_generator.manual_seed(43)
    # libdevice extern calls cannot run in interpreter mode. This exercises
    # the layout, autograd and rounding contract. Only CUDA can certify expf.
    with (
        patch.object(op, "_device", return_value=None),
        patch.object(op, "libdevice", op.tl),
        patch.object(interpreter, "_convert_float", convert),
        patch.object(interpreter.InterpreterBuilder, "create_exp", cpu_exp),
        patch.object(interpreter.InterpreterBuilder, "create_fma", cpu_fma),
        np.errstate(over="ignore", under="ignore"),
    ):
        bits = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16)
        finite = bits[torch.isfinite(bits)]
        assert finite.numel() == 65280
        for b, dy in ((1.0, 1.0), (-0.75, 0.90625)):
            compare(
                finite.clone(), torch.full_like(finite, b), torch.full_like(finite, dy)
            )
        for n in (1, 1031, 65536):
            a, b, dy = torch.randn(3, n, dtype=torch.bfloat16)
            compare(a, b, dy)
        # Demonstrate sensitivity to omitting either intermediate rounding.
        assert not same(
            torch.nn.functional.silu(a) * b,
            (torch.nn.functional.silu(a.float()) * b.float()).bfloat16(),
        )
        assert not same(
            torch.ops.aten.silu_backward(dy * b, a),
            torch.ops.aten.silu_backward(dy.float() * b.float(), a.float()).bfloat16(),
        )
        with np.testing.assert_raises(ValueError):
            torch.autograd.grad(op.gate_bf16_vector(a, b), (a, b), dy[:1].expand_as(dy))


if __name__ == "__main__":
    unittest.main()
