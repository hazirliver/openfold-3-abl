"""Compare with x.float() -> pair_norm -> BF16. H100 checks are opt-in."""

import importlib.util
import os
import re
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
class PairNormBF16(unittest.TestCase):
    def test_guards(self):
        import torch

        from scripts.openbind.profiling.pair_norm_bf16 import _validate, pair_norm_bf16

        affine = torch.empty(128, device="meta")
        for n in (384, 640, 768):
            x = affine.new_empty((1, n, n, 128), dtype=torch.bfloat16)
            _validate(x, affine, affine, 1e-5)
            _validate(x.transpose(-2, -3), affine, affine, 1e-5)
        for bad in (
            x.float(),
            x.half(),
            x[0],
            x[:, :16],
            x.expand(2, -1, -1, -1),
            x.new_empty((1, 128, 128, 128)),
            x.new_empty((1, 384, 384, 256))[..., ::2],
        ):
            with self.assertRaises(ValueError):
                _validate(bad, affine, affine, 1e-5)
        for bad in (
            affine.bfloat16(),
            affine[:64],
            affine.new_empty(256)[::2],
            torch.empty(128),
        ):
            with self.assertRaises(ValueError):
                _validate(x, bad, affine, 1e-5)
            with self.assertRaises(ValueError):
                _validate(x, affine, bad, 1e-5)
        with self.assertRaises(ValueError):
            _validate(x, affine, affine, 1e-6)
        with self.assertRaisesRegex(ValueError, "H100"):
            pair_norm_bf16(x, affine, affine, 1e-5)

    def test_cpu_interpreter(self):
        # Triton reads TRITON_INTERPRET at import time.
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "from scripts.openbind.profiling.test_pair_norm_bf16 "
                "import check_cases; check_cases('cpu', (8,))",
            ],
            cwd=Path(__file__).resolve().parents[3],
            env=dict(os.environ, TRITON_INTERPRET="1", OMP_NUM_THREADS="1"),
            check=True,
            timeout=60,
        )

    def test_sm90(self):
        import triton

        from scripts.openbind.profiling import pair_norm, pair_norm_bf16

        if not triton.__version__.startswith("3.6."):
            self.skipTest("Offline PTX fixture uses Triton 3.6")
        with (
            tempfile.TemporaryDirectory() as cache,
            patch.dict(os.environ, TRITON_CACHE_DIR=cache),
        ):
            for n in (384, 640, 768):
                for swap in (False, True):
                    with self.subTest(n=n, transpose=swap):
                        ref = compile_sm90(pair_norm._forward, n, swap, False)
                        new = compile_sm90(pair_norm_bf16._forward, n, swap, True)
                        ptx = new.asm["ptx"]
                        self.assertTrue(new.asm["cubin"])
                        self.assertEqual(new.metadata.shared, 0)
                        self.assertNotIn("bar.sync", ptx)
                        self.assertEqual(ptx.count("ld.global.v2.b32"), 1)
                        self.assertEqual(ptx.count("st.global.v2.b32"), 1)
                        self.assertEqual(ptx.count("cvt.f32.bf16"), 4)
                        self.assertEqual(ptx.count("cvt.rn.bf16x2.f32"), 2)
                        self.assertEqual(ptx.count("shfl.sync"), 10)
                        self.assertEqual(math_trace(ptx), math_trace(ref.asm["ptx"]))

    @unittest.skipUnless(os.getenv("OF3_PAIR_NORM_H100") == "1", "Opt-in H100 check")
    def test_h100(self):
        import torch

        with torch.random.fork_rng(devices=[0]), torch.cuda.device(0):
            check_cases("cuda", (384, 640, 768))


def compile_sm90(kernel, n, swap, bf16):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    constants = dict(N=n, TRANSPOSE=swap, ROWS=4, EPS=1e-5)
    signature = {
        k: "constexpr" if k in constants else "*fp32" for k in kernel.arg_names
    }
    if bf16:
        signature.update(X="*bf16", Y="*bf16")
    source = ASTSource(
        kernel,
        signature=signature,
        constexprs=constants,
        attrs={(i,): [["tt.divisibility", 16]] for i in range(6)},
    )
    return triton.compile(
        source, target=GPUTarget("cuda", 90, 32), options={"num_warps": 4}
    )


def math_trace(ptx):
    """Keep FP32 instruction order, constants, shuffle masks and dependencies."""
    registers = {}

    def label(match):
        return str(registers.setdefault(match[0], len(registers)))

    trace = []
    for line in ptx.splitlines():
        op = line.strip()
        if op.startswith(("ld.global.v4.b32", "cvt.f32.bf16")):
            # Seed register labels in channel order, before first use.
            re.sub(r"%r\d+", label, op)
        elif op.startswith(("add.f32", "mul.f32", "fma.", "rsqrt.", "shfl.sync")):
            trace.append(re.sub(r"%r\d+", label, op))
    return trace


def same_bits(actual, expected):
    import torch

    assert actual.dtype == expected.dtype
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def check_cases(device, sizes):
    import torch

    torch.manual_seed(42)
    for n in sizes:
        for swap in (False, True):
            for scale, dx, affine in (
                (1, True, True),
                (0, False, True),
                (1e-4, True, False),
            ):
                x = (torch.randn(1, n, n, 128, device=device) * scale).bfloat16()
                if swap:
                    x = x.transpose(1, 2)
                w, b = torch.randn(2, 128, device=device)
                check_case(
                    x.requires_grad_(dx),
                    w.requires_grad_(affine),
                    b.requires_grad_(affine),
                )


def check_case(x, w, b):
    import torch

    from scripts.openbind.profiling.pair_norm import _PairNorm, pair_norm
    from scripts.openbind.profiling.pair_norm_bf16 import (
        _forward,
        _PairNormBF16,
        pair_norm_bf16,
    )

    old = pair_norm if x.is_cuda else _PairNorm.apply
    new = pair_norm_bf16 if x.is_cuda else _PairNormBF16.apply
    reference = old(x.float(), w, b, 1e-5)
    expected = reference.bfloat16()
    actual = new(x, w, b, 1e-5)
    assert actual.is_contiguous()
    saved = actual.grad_fn.saved_tensors
    assert saved[0].data_ptr() == x.data_ptr() and saved[0].dtype == torch.bfloat16
    for a, e in zip(saved[1:], reference.grad_fn.saved_tensors[1:], strict=True):
        same_bits(a, e)

    if x.is_cuda:
        same_bits(actual, expected)
    else:
        # Triton 3.6's CPU interpreter truncates FP32 stores to BF16. Check
        # all bits before the store, then the interpreter's conversion. SM90
        # round-to-nearest-even is checked independently in the compiled PTX.
        n = x.shape[1]
        y = torch.empty_like(reference)
        mean, rstd = (torch.empty_like(t) for t in saved[-2:])
        _forward[(n * n // 4,)](
            x, w, b, y, mean, rstd, n, not x.is_contiguous(), 4, 1e-5, num_warps=4
        )
        same_bits(y, reference)
        if not torch.equal(actual, expected):
            truncated = (y.view(torch.int32) >> 16).short().view(torch.bfloat16)
            same_bits(actual, truncated)

    inputs = tuple(t for t in (x, w, b) if t.requires_grad)
    dy = torch.randn_like(x)
    before = torch.autograd.grad(expected, inputs, dy)
    after = torch.autograd.grad(actual, inputs, dy)
    for a, e in zip(after, before, strict=True):
        same_bits(a, e)


if __name__ == "__main__":
    unittest.main()
