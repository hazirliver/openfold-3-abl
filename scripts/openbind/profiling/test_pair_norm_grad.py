"""Synthetic CPU and offline SM90 checks of the pair normalization backward."""

import importlib.util
import itertools
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
    "Requires PyTorch and Triton",
)
class PairNormGrad(unittest.TestCase):
    def test_guards(self):
        import torch

        from scripts.openbind.profiling import pair_norm_grad as op

        w = torch.empty(128, device="meta")
        for n in (384, 640, 768):
            x = w.new_empty((1, n, n, 128), dtype=torch.bfloat16)
            for swap_x, swap_dy in itertools.product((False, True), repeat=2):
                op._validate_grad(
                    x.transpose(1, 2) if swap_x else x,
                    x.transpose(1, 2) if swap_dy else x,
                )
            with self.assertRaisesRegex(ValueError, "H100"):
                op.pair_norm_grad(x, w, w, 1e-5)
            with self.assertRaisesRegex(ValueError, "BF16"):
                op.pair_norm_grad(x.float(), w, w, 1e-5)
        for bad in (
            x[0],
            x.float(),
            x[:, :1].expand_as(x),
            x.new_empty((1, n, n, 256))[..., ::2],
            torch.empty((), dtype=torch.bfloat16).expand_as(x),
        ):
            with self.assertRaises(ValueError):
                op._validate_grad(x, bad)

    def test_cpu_interpreter(self):
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "from scripts.openbind.profiling.test_pair_norm_grad "
                "import check_interpreter; check_interpreter()",
            ],
            cwd=Path(__file__).resolve().parents[3],
            env=dict(os.environ, TRITON_INTERPRET="1", OMP_NUM_THREADS="1"),
            check=True,
            timeout=60,
        )

    def test_sm90(self):
        import triton

        from scripts.openbind.profiling import pair_norm_grad as op

        if not triton.__version__.startswith("3.6."):
            self.skipTest("Offline PTX fixture uses Triton 3.6")
        self.assertLessEqual(op._GROUPS * 256 * 4, 2 * 1024**2)
        with (
            tempfile.TemporaryDirectory() as cache,
            patch.dict(os.environ, TRITON_CACHE_DIR=cache),
        ):
            self.check_kernel(
                op._affine, dict(GROUPS=op._GROUPS, COLS=op._COLS), warps=8
            )
            for n in (384, 640, 768):
                for tx, ty in itertools.product((False, True), repeat=2):
                    with self.subTest(n=n, transpose_x=tx, transpose_dy=ty):
                        constants = dict(
                            N=n, SWAP_X=tx, SWAP_DY=ty, GROUPS=op._GROUPS, ROWS=op._ROWS
                        )
                        ptx = self.check_kernel(op._backward, constants, warps=4)
                        # One BF16 vector each from X and DY per lane and
                        # one rounded BF16 store. Only the epilogue needs
                        # cross-warp reductions for the partial affine sums.
                        self.assertEqual(ptx.count("ld.global.v2.b32"), 2)
                        self.assertEqual(ptx.count("st.global.v2.b32"), 1)
                        self.assertEqual(ptx.count("cvt.rn.bf16x2.f32"), 2)
                        body = ptx.split("st.global.v2.b32")[0]
                        self.assertEqual(body.count("shfl.sync"), 10)
                        # Two descending butterfly trees. Four affine FMAs,
                        # three within each lane and four on the output.
                        self.assertEqual(body.count("fma.rn.f32"), 11)
                        self.assertEqual(
                            [
                                int(line.split(",")[2])
                                for line in body.splitlines()
                                if "shfl.sync.bfly.b32" in line
                            ],
                            [16, 8, 4, 2, 1] * 2,
                        )
                        self.assertNotIn("bar.sync", body)

    def check_kernel(self, kernel, constants, warps):
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        pointers = [k for k in kernel.arg_names if k not in constants]
        signature = {
            k: "*bf16" if k in ("X", "DY", "DX") else "*fp32" for k in pointers
        }
        signature.update(dict.fromkeys(constants, "constexpr"))
        source = ASTSource(
            kernel,
            signature=signature,
            constexprs=constants,
            attrs={(i,): [["tt.divisibility", 16]] for i in range(len(pointers))},
        )
        result = triton.compile(
            source,
            target=GPUTarget("cuda", 90, 32),
            options={"num_warps": warps, "enable_fp_fusion": warps != 4},
        )
        self.assertTrue(result.asm["cubin"])
        ptx = result.asm["ptx"]
        for op in ("atom.", "red.global", "ld.local", "st.local"):
            self.assertNotIn(op, ptx)
        return ptx


def check_interpreter():
    import torch

    from scripts.openbind.profiling import pair_norm_grad as op

    torch.random.default_generator.manual_seed(42)
    # Check every production partial slot. Bounded integers sum exactly.
    partial = torch.randint(-100, 100, (op._GROUPS, 2, 128)).float()
    dw, db = torch.empty(128), torch.empty(128)
    op._affine[(256 // op._COLS,)](partial, dw, db, op._GROUPS, op._COLS, num_warps=8)
    assert torch.equal(torch.stack((dw, db)), partial.sum(dim=0))

    # A small grid still forces several iterations of every row group.
    with patch.object(op, "_GROUPS", 4):
        for swap_x, swap_dy in itertools.product((False, True), repeat=2):
            for scale in (1.0, 0.0, 1e-4):
                x = (torch.randn(1, 8, 8, 128) * scale).bfloat16()
                dy = torch.randn_like(x)
                if swap_x:
                    x = x.transpose(1, 2)
                if swap_dy:
                    dy = dy.transpose(1, 2)
                w, b = torch.randn(2, 128)
                check_case(
                    x.requires_grad_(), dy, w.requires_grad_(), b.requires_grad_()
                )


def check_case(x, dy, w, b):
    import torch

    from scripts.openbind.profiling import pair_norm_grad as op
    from scripts.openbind.profiling.pair_norm_bf16 import _PairNormBF16

    inputs = (x, w, b)
    saved = [t.clone() for t in (*inputs, dy)]
    state = torch.get_rng_state()
    ref = _PairNormBF16.apply(*inputs, 1e-5)
    *_, mean, rstd = ref.grad_fn.saved_tensors
    expected = torch.ops.aten.native_layer_norm_backward.default(
        dy.float(), x.float(), [128], mean, rstd, w, b, (True, True, True)
    )

    def gradients():
        y = op._PairNormGrad.apply(*inputs, 1e-5)
        assert torch.equal(y, ref)
        return torch.autograd.grad(y, inputs, dy)

    dx, dw, db = gradients()
    for a, r, original in zip((dx, dw, db), gradients(), inputs, strict=True):
        assert a.is_contiguous() and a.dtype == original.dtype
        assert torch.equal(a.view(torch.uint8), r.view(torch.uint8))
    # Inspect FP32 dx directly since the 3.6 CPU interpreter truncates BF16
    # stores. The compiled kernel's round-to-nearest is checked in test_sm90.
    raw = torch.empty(x.shape, dtype=torch.float32)
    partial = torch.empty((op._GROUPS, 2, 128))
    op._backward[(op._GROUPS,)](
        x,
        dy,
        w,
        mean,
        rstd,
        raw,
        partial,
        x.shape[1],
        not x.is_contiguous(),
        not dy.is_contiguous(),
        op._GROUPS,
        op._ROWS,
        num_warps=4,
    )
    if not torch.equal(dx, raw.bfloat16()):
        assert torch.equal(dx.view(torch.int16), (raw.view(torch.int32) >> 16).short())
    for value, target in zip((raw, dw, db), expected, strict=True):
        relative = (value - target).norm() / target.norm().clamp_min(1e-12)
        assert relative < 1e-5
    assert torch.equal(torch.get_rng_state(), state)
    assert all(torch.equal(a, b) for a, b in zip((*inputs, dy), saved, strict=True))


if __name__ == "__main__":
    unittest.main()
