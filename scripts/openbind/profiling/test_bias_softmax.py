"""No CUDA required. Only the standalone H100 harness tests numerical kernels."""

import ctypes as ct
import sys
import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind.profiling import bias_softmax as op
from scripts.openbind.profiling import check_bias_layout as layout


def example():
    return {
        k: dict(
            sm=90,
            threads=128,
            registers=96,
            local_bytes=0,
            shared_bytes=12288 if k == "strided" else 0,
        )
        for k in op.KERNELS
    }


class Metadata(unittest.TestCase):
    def test_strict(self):
        row = example()
        row["backward"]["local_bytes"] = 8
        self.assertIs(op.validate(row), row)
        for bad in (None, {}, row | dict(extra={})):
            with self.assertRaises(ValueError):
                op.validate(bad)
        for change in (
            dict(sm=89),
            dict(sm=90.0),
            dict(threads=64),
            dict(registers=True),
            dict(registers=256),
            dict(local_bytes=-1),
            dict(shared_bytes=0),
            dict(extra=0),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                op.validate(row | {"strided": row["strided"] | change})

    def test_grid_coverage(self):
        # One warp per output row. Direct bias stages 4 heads together and
        # loops over 4 samples. Packed and backward use flat consecutive rows.
        _, samples, heads, queries, keys = op.SCORES
        self.assertEqual((samples, heads, queries, keys), (32, 16, 768, 768))
        seen = bytearray(samples * heads * queries)
        for cta in range(len(seen) // 16):
            h0, q, s0 = (cta % 4) * 4, (cta // 4) % queries, 4 * (cta // (4 * queries))
            for s in range(s0, s0 + 4):
                for h in range(h0, h0 + 4):
                    seen[(s * heads + h) * queries + q] += 1
        self.assertEqual(seen, b"\1" * len(seen))
        self.assertEqual(
            sorted(lane + 32 * i for lane in range(32) for i in range(24)),
            list(range(768)),
        )


def tensor(ptr, shape, *, packed=True):
    return SimpleNamespace(
        shape=tuple(shape),
        dtype="float32",
        layout="strided",
        is_cuda=True,
        device=SimpleNamespace(index=2),
        data_ptr=lambda: ptr,
        is_contiguous=lambda: packed,
        contiguous=lambda: tensor(ptr + 32, shape),
        stride=lambda: tuple(layout.metadata(768)["layout"]["bias_stride"]["strided"]),
        is_conj=lambda: False,
        is_neg=lambda: False,
    )


class Launch(unittest.TestCase):
    def setUp(self):
        self.shapes = layout.metadata(768)["layout"]
        self.x = tensor(64, self.shapes["scores_shape"])
        self.mask = tensor(80, self.shapes["mask_shape"])
        self.bias = tensor(96, self.shapes["bias_shape"], packed=False)
        self.out = tensor(112, self.shapes["scores_shape"])
        self.cuda = SimpleNamespace(
            current_device=lambda: 2,
            get_device_name=lambda device: layout.metadata(768)["device"],
            get_device_capability=lambda device: (9, 0),
            current_stream=lambda device: SimpleNamespace(
                cuda_stream=2**51 + device.index
            ),
        )
        torch = SimpleNamespace(
            cuda=self.cuda,
            float32="float32",
            strided="strided",
            empty_like=lambda x: self.out,
        )
        self.enterContext(patch.dict(sys.modules, torch=torch))
        self.build = self.enterContext(patch.object(op.subprocess, "run"))
        self.lib = Mock()
        self.enterContext(patch.object(op.ct, "CDLL", return_value=self.lib))
        self.lib.launch.return_value = 0

        def describe(i, fields):
            fields[:] = list(example()[op.KERNELS[i]].values())
            return 0

        self.lib.describe.side_effect = describe
        op._load.cache_clear()
        self.addCleanup(op._load.cache_clear)

    def test_build_and_current_stream(self):
        def compiler(cmd, *, cwd, check, timeout):
            self.assertEqual(cmd[0], "/usr/local/cuda/bin/nvcc")
            self.assertIn("-arch=sm_90", cmd)
            self.assertIn("--ftz=false", cmd)
            self.assertIn("--prec-div=true", cmd)
            self.assertNotIn("--use_fast_math", cmd)
            self.assertTrue(check and 0 < timeout <= 120)
            self.assertEqual(cwd.stat().st_mode & 0o077, 0)
            self.assertEqual((cwd / "kernel.cu").read_text(), op.CUDA)

        self.build.side_effect = compiler
        report = op.build()
        self.assertEqual(report, example())
        report["backward"]["registers"] = 1
        self.assertEqual(op.build(), example())
        self.assertFalse(self.build.call_args.kwargs["cwd"].exists())
        self.assertEqual(self.lib.launch.argtypes, [ct.c_int] + [ct.c_void_p] * 5)
        self.assertIs(op._forward(self.x, self.mask, self.bias), self.out)
        self.lib.launch.assert_called_with(0, 64, 80, 96, 112, 2**51 + 2)
        op._forward(self.x, self.mask, self.bias.contiguous())
        self.lib.launch.assert_called_with(1, 64, 80, 128, 112, 2**51 + 2)
        dy = tensor(160, op.SCORES, packed=False)
        op._backward(self.out, dy)
        self.lib.launch.assert_called_with(2, 112, 192, None, 112, 2**51 + 2)
        self.build.assert_called_once()

    def test_wrong_device_or_layout(self):
        for obj, key, bad in (
            (self.x, "device", SimpleNamespace(index=0)),
            (self.x, "shape", (1, 32, 16, 768, 767)),
            (self.x, "dtype", "float16"),
            (self.x, "is_cuda", False),
            (self.mask, "is_contiguous", lambda: False),
            (self.mask, "is_neg", lambda: True),
            (self.bias, "data_ptr", lambda: 100),
            (self.bias, "stride", lambda: (0, 0, 16, 768, 1)),
            (self.cuda, "get_device_capability", lambda device: (8, 0)),
        ):
            with (
                self.subTest(key=key),
                patch.object(obj, key, bad),
                self.assertRaises(ValueError),
            ):
                op._forward(self.x, self.mask, self.bias)
        with self.assertRaises(ValueError):
            op._backward(self.x, self.mask)
        self.build.assert_not_called()
        self.lib.launch.assert_not_called()

    def test_error_propagation(self):
        self.lib.describe.side_effect = None
        self.lib.describe.return_value = 3
        with self.assertRaisesRegex(RuntimeError, "status 3"):
            op.build()
        self.lib.launch.assert_not_called()
        with patch.object(op, "_load", return_value=(self.lib, example())):
            self.lib.launch.return_value = 9
            with self.assertRaisesRegex(RuntimeError, "status 9"):
                op._forward(self.x, self.mask, self.bias)


@unittest.skipUnless(find_spec("torch"), "needs PyTorch CPU")
class Autograd(unittest.TestCase):
    def test_broadcast_and_checkpoint(self):
        import torch
        from torch.utils.checkpoint import checkpoint

        gen = torch.Generator().manual_seed(42)
        x = torch.randn(1, 3, 4, 7, 7, generator=gen, requires_grad=True)
        mask = torch.randn(1, 1, 1, 1, 7, generator=gen, requires_grad=True)
        bias = (
            torch.randn(1, 1, 7, 7, 4, generator=gen)
            .permute(0, 1, 4, 2, 3)
            .requires_grad_()
        )
        dy = torch.randn(x.shape, generator=gen).transpose(-1, -2)
        leaves = (x, mask, bias)

        def forward(x, m, b):
            return ((x + m) + b).softmax(-1)

        def backward(p, upstream):
            return torch.ops.aten._softmax_backward_data(upstream, p, -1, torch.float32)

        ref = forward(*leaves)
        grads = torch.autograd.grad(ref, leaves, dy)
        for packed in (False, True):
            args = (x, mask, bias.contiguous() if packed else bias)
            with (
                patch.object(op, "_forward", side_effect=forward) as f,
                patch.object(op, "_backward", side_effect=backward) as b,
            ):
                actual = checkpoint(op.apply, *args, use_reentrant=False)
                actual_grads = torch.autograd.grad(actual, leaves, dy)
                self.assertEqual((f.call_count, b.call_count), (2, 1))
            for u, v in zip((ref, *grads), (actual, *actual_grads), strict=True):
                self.assertEqual(u.shape, v.shape)
                self.assertTrue(torch.equal(u.view(torch.int32), v.view(torch.int32)))


if __name__ == "__main__":
    unittest.main()
