"""CPU integrity checks and offline SM90 compilation for the output gate VJP."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


def _ordered(dy, o, gate):
    """CUDA 2.10 BF16 ordering. CPU sigmoid_backward uses different opmath."""
    import torch

    dg = dy * o
    inner = dg * (torch.ones_like(gate) - gate)
    return inner * gate, dy * gate


@unittest.skipUnless(
    all(importlib.util.find_spec(m) for m in ("torch", "triton")),
    "Requires PyTorch and Triton",
)
class OutputGateVjpTest(unittest.TestCase):
    def test_contract(self):
        import torch

        from scripts.openbind.profiling import output_gate_vjp as vjp

        dy, o, gate, da, do = (
            torch.empty(128, 128, dtype=torch.bfloat16) for _ in range(5)
        )
        with self.assertRaisesRegex(ValueError, "H100"):
            vjp.fused(dy, o, gate)
        with patch.object(vjp, "_device"), patch.object(vjp, "_launch") as call:
            for args in (
                (dy.T, o, gate),
                (dy, o.float(), gate),
                (dy, o, gate.float()),
                (dy, o, gate[:1]),
                (dy, o, gate._neg_view()),
                (dy[:0], o[:0], gate[:0]),
            ):
                with self.assertRaises(ValueError):
                    vjp.fused(*args)
            with torch.enable_grad(), self.assertRaisesRegex(ValueError, "no-grad"):
                vjp.launch(dy, o, gate, da, do)
            with torch.no_grad():
                for dst in (
                    (gate, do),
                    (da, dy),
                    (da, da),
                    (da, do.T),
                    (da, do.float()),
                    (da, do.detach().requires_grad_()),
                ):
                    with self.assertRaises(ValueError):
                        vjp.launch(dy, o, gate, *dst)
                call.assert_not_called()
                self.assertIs(vjp.launch(dy, o, gate, da, do), call.return_value)
                first, second = vjp.fused(dy, o, gate)
                self.assertEqual(call.call_count, 2)
                self.assertIs(call.call_args.args[3], first)
                self.assertIs(call.call_args.args[4], second)
                self.assertEqual(
                    len({t.data_ptr() for t in (dy, o, gate, first, second)}), 5
                )

    def test_interpreter(self):
        import triton

        if not triton.__version__.startswith("3.6."):
            self.skipTest("Interpreter adapters target Triton 3.6")
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "from scripts.openbind.profiling.test_output_gate_vjp "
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

        from scripts.openbind.profiling import output_gate_vjp as vjp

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
            for n in (768**2 * 128, 65280, 1025):
                const = dict(N=n, BLOCK=vjp._BLOCK)
                pointers = ("DY", "O", "G", "DA", "DO")
                source = ASTSource(
                    vjp._backward,
                    signature=dict.fromkeys(pointers, "*bf16")
                    | dict.fromkeys(const, "constexpr"),
                    constexprs=const,
                    attrs={
                        (i,): [["tt.divisibility", 16]] for i in range(len(pointers))
                    },
                )
                kernel = triton.compile(
                    source, target=GPUTarget("cuda", 90, 32), options=vjp._FLAGS
                )
                self.assertTrue(kernel.asm["cubin"])
                self.assertEqual(kernel.metadata.shared, 0)
                ptx = kernel.asm["ptx"]
                if n % 8 == 0:
                    self.assertEqual(ptx.count("ld.global.v4"), 3)
                    self.assertEqual(ptx.count("st.global.v4"), 2)
                for bad in ("ld.local", "st.local", "atom.", ".ftz", "fma.rn"):
                    self.assertNotIn(bad, ptx)
                for name, count in (("sub", 8), ("mul", 32)):
                    op = f"{name}.rn.bf16"
                    self.assertEqual(ptx.count(op) + ptx.count(op + "x2"), count)
                if dump.is_file():
                    cubin = Path(tmp) / "vjp.cubin"
                    cubin.write_bytes(kernel.asm["cubin"])
                    sass = subprocess.check_output(
                        [str(dump), "-sass", "-res-usage", str(cubin)], text=True
                    )
                    self.assertIn("STACK:0", sass)
                    self.assertIn("LOCAL:0", sass)
                    self.assertNotIn("LDL", sass)
                    self.assertNotIn("STL", sass)


def rehearsal():
    """Emulate BF16 loads and conversions on the CPU, retaining signed zeros."""
    import numpy as np
    import torch
    import triton.runtime.interpreter as interpreter

    from scripts.openbind.profiling import output_gate_vjp as vjp

    tl = vjp.tl
    convert = interpreter._convert_float

    def cast(data, src, dst, mode):
        if src == tl.float32 and dst == tl.bfloat16:
            return torch.from_numpy(data).bfloat16().view(torch.uint16).numpy()
        if src == tl.bfloat16 and dst == tl.float32:
            return (data.astype(np.uint32) << 16).view(np.float32)
        return convert(data, src, dst, mode)

    def same(a, b):
        return torch.equal(a.view(torch.int16), b.view(torch.int16))

    gen = torch.Generator().manual_seed(42)
    raw = (
        torch.arange(-32768, 32768, dtype=torch.int32)
        .to(torch.int16)
        .view(torch.bfloat16)
    )
    gate = torch.sigmoid(raw[torch.isfinite(raw)])
    assert gate.numel() == 65280
    dy, o = (torch.randn(gate.shape, generator=gen).bfloat16() for _ in range(2))
    dy[::127] = -0.0
    dy[1::127] = -1.0
    da, _ = _ordered(dy, o, gate)
    dg = dy * o
    assert not same(da, (dg * gate) * (1 - gate))
    assert not same(da, dg * (gate * (1 - gate)))
    assert not same(da, (dg.float() * (1 - gate.float()) * gate.float()).bfloat16())
    assert not same(
        da, (dy.float() * o.float() * (1 - gate.float()) * gate.float()).bfloat16()
    )
    ones = torch.ones_like(gate)
    state = torch.get_rng_state()
    with (
        torch.no_grad(),
        patch.object(vjp, "_device"),
        patch.object(interpreter, "_convert_float", cast),
    ):
        for inputs in (
            (ones, ones, gate),
            (dy, o, gate),
            (dy[:1025], o[:1025], gate[:1025]),
            tuple(t[:16384].view(1, 8, 16, 128) for t in (dy, o, gate)),
        ):
            before = tuple(t.clone() for t in inputs)
            expected = _ordered(*inputs)
            result = vjp.fused(*inputs)
            assert all(same(g, ref) for g, ref in zip(result, expected, strict=True))
            buffers = tuple(torch.full_like(t, float("nan")) for t in expected)
            vjp.launch(*inputs, *buffers)
            assert all(same(g, ref) for g, ref in zip(buffers, expected, strict=True))
            assert all(same(t, c) for t, c in zip(inputs, before, strict=True))
        assert torch.equal(state, torch.get_rng_state())


if __name__ == "__main__":
    unittest.main()
