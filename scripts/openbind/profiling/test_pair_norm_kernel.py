"""Offline H100 compilation, shape guards and Triton interpreter coverage."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
    "Requires PyTorch and Triton",
)
class PairNormKernel(unittest.TestCase):
    def test_guards(self):
        import torch

        from scripts.openbind.profiling.pair_norm import _validate

        x = torch.empty((1, 384, 384, 128), device="meta")
        a = x.new_empty(128)
        _validate(x, a, a, 1e-5)
        _validate(x.transpose(1, 2), a, a, 1e-5)
        for bad in (
            x[0],
            x[:, :16],
            x.bfloat16(),
            x[:, :, :, :127],
            x.new_empty((1, 386, 386, 128)),
            x.new_empty((1, 384, 384, 256))[..., ::2],
        ):
            with self.assertRaises(ValueError):
                _validate(bad, a, a, 1e-5)
        with self.assertRaises(ValueError):
            _validate(x, a, a, 1e-6)
        with self.assertRaises(ValueError):
            _validate(x, a, a[:127], 1e-5)

    def test_cpu_interpreter(self):
        # Enable interpretation before Triton import, even if other tests
        # have already imported the JIT compiler in the parent process.
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "from scripts.openbind.profiling.test_pair_norm_kernel "
                "import check_interpreter; check_interpreter()",
            ],
            cwd=Path(__file__).resolve().parents[3],
            env=dict(os.environ, TRITON_INTERPRET="1", OMP_NUM_THREADS="1"),
            check=True,
            timeout=60,
        )

    def test_sm90(self):
        import triton

        if not triton.__version__.startswith("3.6."):
            self.skipTest("Offline compiler fixture uses Triton 3.6")
        with tempfile.TemporaryDirectory() as cache:
            from unittest.mock import patch

            with patch.dict(os.environ, TRITON_CACHE_DIR=cache):
                for result in compile_sm90():
                    self.assertGreater(result["cubin_bytes"], 0)
                    self.assertEqual(result["shared_bytes"], 0)
                    self.assertEqual(result["cta_barriers"], 0)


def check_interpreter():
    import torch

    from scripts.openbind.profiling.pair_norm import _PairNorm

    torch.manual_seed(42)
    for magnitude in (0, 1, 1e-4):
        for swap in (False, True):
            x = torch.randn(1, 8, 8, 128) * magnitude
            if swap:
                x = x.transpose(1, 2)
            w, b = torch.randn(2, 128)
            inputs = (x.requires_grad_(), w.requires_grad_(), b.requires_grad_())
            dy = torch.randn_like(x)
            expected = torch.nn.functional.layer_norm(x, [128], w, b, 1e-5)
            actual = _PairNorm.apply(x, w, b, 1e-5)
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-6)
            stock = torch.autograd.grad(expected, inputs, dy)
            fused = torch.autograd.grad(actual, inputs, dy)
            for a, e in zip(fused, stock, strict=True):
                torch.testing.assert_close(a, e, rtol=2e-5, atol=2e-4)


def compile_sm90():
    """Describe a 16-byte aligned build without requiring a CUDA device."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from scripts.openbind.profiling.pair_norm import _forward

    for n in (384, 640, 768):
        for transpose in (False, True):
            constants = dict(N=n, TRANSPOSE=transpose, ROWS=4, EPS=1e-5)
            source = ASTSource(
                _forward,
                signature={
                    k: "constexpr" if k in constants else "*fp32"
                    for k in _forward.arg_names
                },
                constexprs=constants,
                attrs={(i,): [["tt.divisibility", 16]] for i in range(6)},
            )
            result = triton.compile(
                source, target=GPUTarget("cuda", 90, 32), options={"num_warps": 4}
            )
            ptx = result.asm["ptx"]
            yield dict(
                triton=triton.__version__,
                tokens=n,
                transposed=transpose,
                cubin_bytes=len(result.asm["cubin"]),
                shared_bytes=result.metadata.shared,
                cta_barriers=ptx.count("bar.sync"),
                warp_shuffles=ptx.count("shfl.sync"),
                vector_loads=ptx.count("ld.global.v4"),
                vector_stores=ptx.count("st.global.v4"),
                local_loads=ptx.count("ld.local"),
                local_stores=ptx.count("st.local"),
            )


if __name__ == "__main__":
    unittest.main()
