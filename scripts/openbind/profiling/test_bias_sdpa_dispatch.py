"""Exercise the isolated SDPA snapshot with meta layouts and CPU math."""

import hashlib
import importlib.util
import subprocess
import unittest
import warnings
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

if importlib.util.find_spec("torch"):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.checkpoint import checkpoint

    from openfold3.core.model.primitives import attention as stock
    from scripts.openbind.profiling.check_bias_sdpa import metadata
else:
    torch = None


def source():
    here = Path(__file__).resolve()
    return subprocess.check_output(
        [
            "patch",
            "--silent",
            "--batch",
            "--fuzz=0",
            "--reject-file=-",
            "-o",
            "-",
            str(here.parents[3] / "openfold3/core/model/primitives/attention.py"),
        ],
        input=here.with_name("bias-sdpa.patch").read_bytes(),
    )


class PatchTest(unittest.TestCase):
    def test_digest(self):
        self.assertEqual(
            hashlib.sha256(source()).hexdigest(),
            "87a5c5e1ac5607333ef0562e7206252b3c81628e7c37c0d1b6a6a37f8e64e846",
        )


def candidate():
    module = ModuleType("bias_sdpa_candidate")
    exec(compile(source(), "bias-sdpa.patch", "exec"), vars(module))
    return module


def layouts(n=768):
    spec = metadata(n)["layout"]

    def view(kind):
        stride = spec[kind + "_stride"]
        if kind == "bias":
            stride = stride["strided"]
        return torch.empty_strided(
            spec[kind + "_shape"], stride, device="meta", requires_grad=True
        )

    mask = torch.empty(spec["mask_shape"], device="meta")
    return view("qkv"), view("qkv"), view("qkv"), mask, view("bias")


@unittest.skipIf(torch is None, "Needs the training environment")
class DispatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = candidate()

    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(42)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(warnings.catch_warnings())
        warnings.filterwarnings("ignore", message=".*CUDA is not available.*")

    def test_guard(self):
        accepts = self.module._shared_sdpa_layout
        q, k, v, mask, bias = args = layouts()
        self.assertFalse(accepts(*args))
        with patch.object(torch.Tensor, "is_cuda", property(lambda t: t.is_meta)):
            self.assertTrue(accepts(*args))
            singleton = [
                t.as_strided(
                    t.shape,
                    [
                        s if n != 1 else 0
                        for n, s in zip(t.shape, t.stride(), strict=True)
                    ],
                )
                for t in args
            ]
            self.assertTrue(accepts(*singleton))
            for n in (384, 640):
                self.assertFalse(accepts(*layouts(n)))
            for i, bad in (
                (0, q.contiguous()),
                (0, q[:, :1]),
                (1, k[..., :-1, :]),
                (2, v[..., :32]),
                (3, torch.empty(mask.shape)),
                (3, mask.detach().requires_grad_()),
                (3, mask.expand(1, 32, 1, 1, 768)),
                (3, torch.empty_strided(mask.shape, (0, 0, 0, 0, 2), device="meta")),
                (4, bias.contiguous()),
                (4, bias.transpose(-1, -2)),
                (4, bias[:, :, :, :-1]),
                (4, bias.expand(1, 32, 16, 768, 768)),
                *((i, t.detach()) for i, t in enumerate(args) if i != 3),
                *((i, t.bfloat16()) for i, t in enumerate(args)),
            ):
                with self.subTest(index=i, shape=bad.shape, stride=bad.stride()):
                    other = list(args)
                    other[i] = bad
                    self.assertFalse(accepts(*other))

    def test_meta_dispatch_and_backend(self):
        q, k, v, mask, bias = layouts()
        spec = metadata(768)
        cuda = torch.backends.cuda
        before = cuda.math_sdp_enabled()

        def efficient(query, key, value, additive, **kwargs):
            self.assertEqual(kwargs, dict(dropout_p=0.0, scale=1.0))
            self.assertTrue(cuda.mem_efficient_sdp_enabled())
            self.assertFalse(
                cuda.math_sdp_enabled()
                or cuda.flash_sdp_enabled()
                or cuda.cudnn_sdp_enabled()
            )
            for x, y in zip((query, key, value), (q, k, v), strict=True):
                self.assertEqual(x.shape, y.shape[1:])
                self.assertEqual(x.stride(), y.stride()[1:])
            self.assertEqual(list(additive.shape), spec["sdpa_bias_shape"])
            self.assertEqual(list(additive.stride()), spec["sdpa_bias_stride"])
            self.assertTrue(additive.requires_grad)
            return query

        with (
            patch.object(torch.Tensor, "is_cuda", property(lambda t: t.is_meta)),
            patch(
                "torch.nn.functional.scaled_dot_product_attention",
                side_effect=efficient,
            ) as body,
            patch.object(
                self.module, "_shared_sdpa", wraps=self.module._shared_sdpa
            ) as counter,
            patch.object(
                self.module, "_efficient_sdpa", wraps=self.module._efficient_sdpa
            ) as inner,
        ):
            out = self.module._attention(q, k, v, [mask, bias], training=True)
            self.assertEqual(out.shape, (1, 32, 16, 768, 48))
            self.assertEqual(out.dtype, q.dtype)
            for hook in (counter, inner):
                hook.assert_called_once_with(q, k, v, mask, bias)
            body.assert_called_once()
            self.assertEqual(cuda.math_sdp_enabled(), before)
            body.side_effect = RuntimeError("kernel unavailable")
            with self.assertRaisesRegex(RuntimeError, "kernel unavailable"):
                self.module._attention(q, k, v, [mask, bias], training=True)
            self.assertEqual(cuda.math_sdp_enabled(), before)

    def test_cpu_training_recompute_and_gradients(self):
        native = stock.Attention(8, 8, 8, 4, 2)
        modified = self.module.Attention(8, 8, 8, 4, 2)
        with torch.no_grad():
            for p in native.parameters():
                p.uniform_(-0.2, 0.2)
        modified.load_state_dict(native.state_dict(), strict=True)
        x = torch.randn(1, 3, 5, 8, requires_grad=True)
        z = torch.randn(1, 1, 5, 5, 2, requires_grad=True)
        mask = torch.tensor([0.0, 0.0, 0.0, 0.0, -1e9]).view(1, 1, 1, 1, 5)
        dy = torch.randn_like(x)
        saved = [t.detach().clone() for t in (x, z, mask, dy)]
        before = torch.get_rng_state()

        def run(layer, high):
            def forward(a, b):
                bias = b.permute(0, 1, 4, 2, 3)
                return layer(a, a, [mask, bias], use_high_precision=high)

            out = checkpoint(forward, x, z, use_reentrant=False)
            gradients = torch.autograd.grad(out, (x, z, *layer.parameters()), dy)
            return out.detach(), *gradients

        def math(backend):
            self.assertEqual(backend, SDPBackend.EFFICIENT_ATTENTION)
            return sdpa_kernel(SDPBackend.MATH)

        for high in (False, True):
            expected = run(native, high)
            with (
                patch.object(self.module, "_shared_sdpa_layout", return_value=True),
                patch("torch.nn.attention.sdpa_kernel", side_effect=math) as backend,
                patch.object(
                    self.module, "_shared_sdpa", wraps=self.module._shared_sdpa
                ) as dispatch,
                patch.object(
                    self.module, "_efficient_sdpa", wraps=self.module._efficient_sdpa
                ) as observed,
                patch.object(modified, "_wrap_up", wraps=modified._wrap_up) as wrap,
            ):
                actual = run(modified, high)
            for hook in (dispatch, observed, backend, wrap):
                self.assertEqual(hook.call_count, 2)
            for call in wrap.call_args_list:
                self.assertEqual(call.args[0].shape, (1, 3, 5, 2, 4))
            self.assertGreater(actual[2].abs().max().item(), 0)
            self.assertFalse(actual[2][..., -1, :].count_nonzero().item())
            for a, b in zip(expected, actual, strict=True):
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
            for original, current in zip(saved, (x, z, mask, dy), strict=True):
                self.assertTrue(torch.equal(original, current))
            self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_fallback(self):
        layer = self.module.Attention(8, 8, 8, 4, 2)
        x = torch.randn(1, 3, 5, 8, requires_grad=True)
        mask = torch.zeros(1, 1, 1, 1, 5)
        bias = torch.randn(1, 1, 5, 5, 2, requires_grad=True).permute(0, 1, 4, 2, 3)
        biases = [mask, bias]
        with patch.object(self.module, "_shared_sdpa") as dispatch:
            layer(x, x, biases)
            with patch.object(self.module, "_shared_sdpa_layout", return_value=True):
                with torch.no_grad():
                    layer(x, x, biases)
                layer(x, x, [bias])
                layer(x, x, [mask, bias, mask])
                layer.eval()(x, x, biases)
                self.module._attention(*layer._prep_qkv(x, x), biases)
            # Non-square, differentiable mask remains a stock operation.
            q, k, v = layer._prep_qkv(x[:, :, :-1], x)
            terms = [mask.requires_grad_(), bias[..., :-1, :]]
            expected = stock._attention(q, k, v, terms)
            actual = self.module._attention(q, k, v, terms, training=True)
            self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(actual.shape, (1, 3, 2, 4, 4))
            a = torch.autograd.grad(expected.sum(), terms)
            b = torch.autograd.grad(actual.sum(), terms)
            for x, y in zip(a, b, strict=True):
                self.assertTrue(torch.equal(x, y))
            dispatch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
