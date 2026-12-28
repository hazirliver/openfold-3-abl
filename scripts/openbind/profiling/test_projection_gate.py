"""Synthetic projection layout checks, CPU interpreter and SM90 offline build."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(
    all(importlib.util.find_spec(m) for m in ("torch", "triton", "gemmi")),
    "Requires PyTorch, Triton and the project runtime",
)
class ProjectionTest(unittest.TestCase):
    def test_contract(self):
        import torch

        from scripts.openbind.profiling import projection_gate as op

        def matrix(m, n):
            return torch.empty((m, n), dtype=torch.bfloat16, device="meta")

        x = matrix(768**2, 128)
        wa, wb = matrix(512, 128), matrix(512, 128)
        y = matrix(768**2, 512)
        config = next(iter(op.CONFIGS))
        with torch.enable_grad(), self.assertRaisesRegex(ValueError, "forward-only"):
            op.launch(x, wa, wb, y, config)
        with torch.no_grad():
            with self.assertRaisesRegex(ValueError, "H100"):
                op.launch(x, wa, wb, y, config)
            for args in (
                (x[:-1], wa, wb, y),
                (x.view(768, 768, 128), wa, wb, y),
                (x.float(), wa, wb, y),
                (x, wa.T, wb, y),
                (x, wa, matrix(128, 512).T, y),
                (x, wa, wb, y[:, :128]),
                (x, wa, wb, matrix(768**2 + 1, 512)[1:]),
                (x, wa, wb._neg_view(), y),
                (x, wa[:1].expand_as(wa), wb, y),
                (x, wa, wb, y.clone().requires_grad_()),
                (x, wa, torch.empty_like(wb, device="cpu"), y),
            ):
                with self.assertRaisesRegex(ValueError, "BF16"):
                    op.launch(*args, config)
            for bad in (None, 1, "other", []):
                with self.assertRaisesRegex(ValueError, "tile"):
                    op.launch(x, wa, wb, y, bad)

    def test_storage_and_grid(self):
        import torch

        from scripts.openbind.profiling import projection_gate as op

        def matrix(m, n):
            return torch.empty((m, n), dtype=torch.bfloat16)

        # Use small CPU buffers to check alias rejection before kernel launch.
        x, wa, wb, y = (
            matrix(128, 128),
            matrix(512, 128),
            matrix(512, 128),
            matrix(128, 512),
        )
        with (
            torch.no_grad(),
            patch.object(op, "ROWS", 128),
            patch.object(op, "_device"),
        ):
            op._layout(x, wa, wb, y)
            for args in (
                (x, wa, wa, y),
                (x, wa, wb, wa.view_as(y)),
                (wa.flatten()[: x.numel()].view_as(x), wa, wb, y),
            ):
                with self.assertRaisesRegex(ValueError, "independent"):
                    op._layout(*args)
            misaligned = torch.frombuffer(
                bytearray(wa.nbytes + 2), dtype=torch.bfloat16, offset=2
            ).view_as(wa)
            with self.assertRaisesRegex(ValueError, "aligned"):
                op._layout(x, misaligned, wb, y)

        for name, (m, n, k, warps, stages) in op.CONFIGS.items():
            self.assertEqual((op.ROWS % m, 512 % n, 128 % k), (0, 0, 0))
            self.assertLessEqual(op.ROWS // m, 65535)
            with patch.object(op, "_layout"), patch.object(op, "_project") as launch:
                result = op.launch(x, wa, wb, y, name)
                launch.__getitem__.assert_called_once_with((512 // n, 768**2 // m))
                fn = launch.__getitem__.return_value
                self.assertIs(result, fn.return_value)
                fn.assert_called_once_with(
                    x,
                    wa,
                    wb,
                    y,
                    M=m,
                    N=n,
                    K=k,
                    num_warps=warps,
                    num_stages=stages,
                    enable_reflect_ftz=False,
                    enable_fp_fusion=True,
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
                "from scripts.openbind.profiling.test_projection_gate "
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

        from scripts.openbind.profiling import projection_gate as op

        if not triton.__version__.startswith("3.6."):
            self.skipTest("PTX assertions target Triton 3.6")
        dump = Path(triton.__file__).parent / "backends/nvidia/bin/cuobjdump"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, TRITON_CACHE_DIR=tmp),
        ):
            for name, (m, n, k, warps, stages) in op.CONFIGS.items():
                tile, flags = op.options(name)
                source = ASTSource(
                    op._project,
                    signature=dict.fromkeys(("X", "WA", "WB", "Y"), "*bf16")
                    | dict.fromkeys(tile, "constexpr"),
                    constexprs=tile,
                    attrs={(i,): [["tt.divisibility", 16]] for i in range(4)},
                )
                result = triton.compile(
                    source, target=GPUTarget("cuda", 90, 32), options=flags
                )
                self.assertTrue(result.asm["cubin"])
                ptx = result.asm["ptx"]
                atom = f"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16"
                self.assertEqual(ptx.count(atom), 2 * k // 16)
                self.assertEqual("cp.async" in ptx, stages > 1)
                lanes = m * n // (warps * 32)
                self.assertEqual(ptx.count("div.rn.f32"), lanes)
                # BF16 rounds of A, B and SiLU, then the packed BF16 product.
                self.assertEqual(
                    ptx.count("cvt.rn.bf16.f32") + 2 * ptx.count("cvt.rn.bf16x2.f32"),
                    3 * lanes,
                )
                self.assertEqual(ptx.count("mul.bf16x2"), lanes // 2)
                self.assertEqual(ptx.count("st.global"), lanes // 8)
                self.assertEqual(ptx.count("st.global.v4.b32"), lanes // 8)
                for bad in (
                    "atom.",
                    "tf32",
                    "div.approx",
                    "div.full",
                    "ld.local",
                    "st.local",
                ):
                    self.assertNotIn(bad, ptx)
                if dump.is_file():
                    cubin = Path(tmp) / "kernel.cubin"
                    cubin.write_bytes(result.asm["cubin"])
                    sass = subprocess.check_output(
                        [dump, "--dump-sass", cubin], text=True
                    )
                    self.assertEqual(sass.count("HGMMA"), 2 * k // 16)
                    self.assertNotRegex(sass, r"\b(LDL|STL)\b")


def rehearsal():
    """Check independent column and row tiles with exactly representable sums.

    The CPU interpreter uses uint16 storage for BF16. Supply its missing
    conversion, BF16 dot and exp adapters. This checks the kernel's dataflow
    and rounding, independent of GPU reduction order or CUDA expf behavior.
    """
    import numpy as np
    import torch
    import triton.runtime.interpreter as interpreter

    from scripts.openbind.profiling import gate_bf16
    from scripts.openbind.profiling import projection_gate as op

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
        result = widen(a.data) @ widen(b.data) + acc.data
        return interpreter.TensorHandle(result, tl.float32)

    def cpu_exp(builder, arg):
        return builder.unary_op(arg, lambda data: torch.from_numpy(data).exp().numpy())

    torch.random.default_generator.manual_seed(42)
    x = torch.randint(-16, 17, (256, 128)).bfloat16() / 16
    wa, wb = (torch.randint(-16, 17, (512, 128)).bfloat16() / 64 for _ in range(2))
    a, b = (torch.nn.functional.linear(x, w) for w in (wa, wb))
    expected = torch.nn.functional.silu(a) * b
    # Omitting either projection round or the SiLU round changes the answer.
    raw_a, raw_b = (x.float() @ w.float().T for w in (wa, wb))
    for variant in (
        torch.nn.functional.silu(raw_a).bfloat16() * b,
        torch.nn.functional.silu(a).float() * raw_b,
        torch.nn.functional.silu(a.float()) * b.float(),
    ):
        assert not torch.equal(variant.bfloat16(), expected)
    copies = [t.clone() for t in (x, wa, wb)]
    state = torch.get_rng_state()
    with (
        torch.no_grad(),
        patch.object(gate_bf16, "libdevice", tl),
        patch.object(interpreter, "_convert_float", cast),
        patch.object(interpreter.InterpreterBuilder, "create_exp", cpu_exp),
        patch.object(interpreter.InterpreterBuilder, "create_dot", dot),
    ):
        for name, (m, n, *_) in op.CONFIGS.items():
            tile, options = op.options(name)
            y = torch.full_like(expected, float("nan"))
            op._project[(512 // n, len(x) // m)](x, wa, wb, y, **tile, **options)
            assert torch.equal(expected.view(torch.int16), y.view(torch.int16)), name
            assert torch.equal(state, torch.get_rng_state())
            assert all(
                torch.equal(t, c) for t, c in zip((x, wa, wb), copies, strict=True)
            )


if __name__ == "__main__":
    unittest.main()
