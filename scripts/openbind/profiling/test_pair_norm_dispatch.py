"""Exercise the isolated PairBlock patch. Set OF3_PAIR_NORM_H100=1 on H100."""

import importlib.util
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

if importlib.util.find_spec("torch") is not None:
    import numpy as np
    import torch
    from torch.utils.checkpoint import checkpoint

    from openfold3.core.model.latent import base_blocks as stock
    from openfold3.core.model.primitives import LayerNorm
else:
    torch = None


def candidate():
    """Apply the experiment to stdout, leaving the source tree untouched."""
    here = Path(__file__).resolve()
    staged = here.with_name("pair_norm_staged.py")
    if os.getenv("OF3_PAIR_NORM_H100") == "1" and staged.exists():
        from scripts.openbind.profiling import pair_norm_staged

        return pair_norm_staged
    source = here.parents[3] / "openfold3/core/model/latent/base_blocks.py"
    code = subprocess.check_output(
        [
            "patch",
            "--silent",
            "--batch",
            "--fuzz=0",
            "--reject-file=-",
            "-o",
            "-",
            str(source),
        ],
        input=here.with_name("pair-norm.patch").read_bytes(),
    )
    module = ModuleType("pair_norm_blocks")
    exec(compile(code, "pair-norm.patch", "exec"), vars(module))
    return module


def block(module, width=128):
    return module.PairBlock(width, width, 32, 4, "swiglu", 4, 0.25, False, 1e8)


def layered_candidate():
    """Apply both patches in runner order to an isolated source copy."""
    here = Path(__file__).resolve()
    source = Path("openfold3/core/model/latent/base_blocks.py")
    with tempfile.TemporaryDirectory() as root:
        target = Path(root) / source
        target.parent.mkdir(parents=True)
        target.write_bytes((here.parents[3] / source).read_bytes())
        for name in ("pair-norm.patch", "pair-bf16.patch"):
            subprocess.run(
                ["git", "apply", "--no-index", str(here.with_name(name))],
                cwd=root,
                check=True,
            )
        module = ModuleType("pair_bf16_blocks")
        exec(compile(target.read_bytes(), "pair-bf16.patch", "exec"), vars(module))
        return module


def gradients(layer, x, dy):
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        y = checkpoint(layer, x, use_reentrant=False)
    return y.detach(), *torch.autograd.grad(y, (x, layer.weight, layer.bias), dy)


@unittest.skipIf(torch is None, "Requires the OF3 training environment")
class PairNormDispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = candidate()

    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(42)

    def test_scope_state_and_parameter_identity(self):
        def make(module):
            np.random.seed(42)
            random.seed(42)
            torch.random.default_generator.manual_seed(42)
            result = block(module)
            return result, (random.random(), np.random.rand(), torch.rand(()).item())

        native, state = make(stock)
        actual, after = make(self.module)
        self.assertEqual(after, state)
        self.assertEqual(list(native.state_dict()), list(actual.state_dict()))
        for key, t in native.state_dict().items():
            self.assertTrue(torch.equal(t, actual.state_dict()[key]), key)
        actual.load_state_dict(native.state_dict(), strict=True)
        self.assertEqual(
            [
                n
                for n, m in actual.named_modules()
                if isinstance(m, self.module._PairLayerNorm)
            ],
            [
                f"{n}.layer_norm"
                for n in ("tri_att_start", "tri_att_end", "pair_transition")
            ],
        )
        self.assertFalse(
            any(
                isinstance(m, self.module._PairLayerNorm)
                for m in block(self.module, 64).modules()
            )
        )
        original = LayerNorm(128)
        replacement = self.module._PairLayerNorm(original)
        self.assertIs(replacement.weight, original.weight)
        self.assertIs(replacement.bias, original.bias)

    def test_stock_fallback(self):
        layer = self.module._PairLayerNorm(LayerNorm(128))
        self.assertFalse(self.module._pair_norm_device(torch.device("cpu")))
        with patch.object(layer, "_fused", side_effect=AssertionError):
            x = torch.randn(1, 8, 8, 128)
            with patch.object(self.module, "_PAIR_NORM_CROPS", (8,)):
                self.assertTrue(torch.equal(layer(x), LayerNorm.forward(layer, x)))
                with patch.object(self.module, "_pair_norm_device", return_value=True):
                    for value in (
                        x[0],
                        x[:, :7],
                        x.half(),
                        x.expand(2, -1, -1, -1),
                        torch.randn(1, 8, 8, 256)[..., ::2],
                    ):
                        self.assertTrue(
                            torch.equal(layer(value), LayerNorm.forward(layer, value))
                        )
                    layer.eval()
                    self.assertTrue(torch.equal(layer(x), LayerNorm.forward(layer, x)))

    def test_pair_block_routes_three_calls(self):
        pair = block(self.module)
        z = torch.randn(1, 8, 8, 128)
        mask = torch.ones(1, 8, 8)
        calls = []

        def norm(layer, x, weight, bias):
            calls.append((layer, x.is_contiguous()))
            return torch.nn.functional.layer_norm(x, (128,), weight, bias, layer.eps)

        def attention(q_x, **kwargs):
            return q_x

        # The training adapter replaces MHA inside each orientation. Preserve
        # the actual transposes, residual adds, dropout and transition here.
        with (
            torch.no_grad(),
            patch.object(self.module, "_PAIR_NORM_CROPS", (8,)),
            patch.object(self.module, "_pair_norm_device", return_value=True),
            patch.object(self.module._PairLayerNorm, "_fused", norm),
            patch.object(pair.tri_att_start.mha, "forward", attention),
            patch.object(pair.tri_att_end.mha, "forward", attention),
        ):
            z = pair.tri_att_start_end(z, None, mask, False, False)
            pair.pair_transition(z, mask=mask)
        self.assertEqual(
            calls,
            [
                (pair.tri_att_start.layer_norm, True),
                (pair.tri_att_end.layer_norm, False),
                (pair.pair_transition.layer_norm, True),
            ],
        )

    def check_layouts(self, device, n, simulate):
        original = LayerNorm(128).to(device)
        with torch.no_grad():
            original.weight.normal_()
            original.bias.normal_()
        layer = self.module._PairLayerNorm(original)
        calls = []
        kernel = self.module._PairLayerNorm._fused

        def observe(self_, x, weight, bias):
            self.assertFalse(torch.is_autocast_enabled(device))
            self.assertEqual(x.dtype, torch.float32)
            self.assertIs(weight, original.weight)
            self.assertIs(bias, original.bias)
            calls.append((x.is_contiguous(), torch.is_grad_enabled()))
            if simulate:
                return torch.nn.functional.layer_norm(
                    x, (128,), weight, bias, self_.eps
                )
            return kernel(self_, x, weight, bias)

        with patch.object(self.module._PairLayerNorm, "_fused", observe):
            for dtype in (torch.float32, torch.bfloat16):
                for transposed in (False, True):
                    with self.subTest(dtype=dtype, transposed=transposed):
                        x = torch.randn(1, n, n, 128, device=device, dtype=dtype)
                        if transposed:
                            x = x.transpose(1, 2)
                        x.requires_grad_()
                        dy = torch.randn_like(x)
                        expected = gradients(original, x, dy)
                        calls.clear()
                        actual = gradients(layer, x, dy)
                        # One original call, one nonreentrant recomputation.
                        self.assertEqual(calls, [(not transposed, True)] * 2)
                        errors = []
                        for a, b in zip(actual, expected, strict=True):
                            self.assertEqual(a.dtype, b.dtype)
                            self.assertTrue(torch.isfinite(a).all())
                            if simulate:
                                self.assertTrue(torch.equal(a, b))
                            else:
                                error = (
                                    a.float() - b.float()
                                ).norm() / b.float().norm()
                                self.assertLess(error.item(), 0.002)
                                errors.append(error.item())
                        with torch.no_grad():
                            recycled = layer(x)
                        self.assertEqual(calls[-1], (not transposed, False))
                        self.assertTrue(torch.equal(recycled, actual[0]))
                        if not simulate:
                            print(
                                json.dumps(
                                    dict(
                                        tokens=n,
                                        transposed=transposed,
                                        dtype=str(dtype),
                                        relative_l2=errors,
                                        checkpoint_calls=2,
                                        recycle_exact=True,
                                    ),
                                    allow_nan=False,
                                ),
                                flush=True,
                            )

    def test_cpu_autocast_and_checkpoint(self):
        with (
            patch.object(self.module, "_pair_norm_device", return_value=True),
            patch.object(self.module, "_PAIR_NORM_CROPS", (8,)),
        ):
            self.check_layouts("cpu", 8, simulate=True)

    @unittest.skipUnless(
        Path(__file__).with_name("pair-bf16.patch").is_file(),
        "The original H100 probe stages only pair-norm.patch",
    )
    def test_layered_bf16_dispatch(self):
        module = layered_candidate()
        original = LayerNorm(128)
        layer = module._PairLayerNorm(original)
        self.assertIs(layer.weight, original.weight)
        self.assertIs(layer.bias, original.bias)

        def provider(dtype):
            def forward(x, weight, bias, eps):
                self.assertFalse(torch.is_autocast_enabled("cpu"))
                self.assertEqual(x.dtype, dtype)
                self.assertIs(weight, original.weight)
                self.assertIs(bias, original.bias)
                return torch.nn.functional.layer_norm(
                    x.float(), (128,), weight, bias, eps
                ).to(dtype)

            return forward

        # Substitute only the two kernels. Exercise both actual dispatch methods.
        providers = {}
        for name, dtype in (
            ("pair_norm", torch.float32),
            ("pair_norm_bf16", torch.bfloat16),
        ):
            path = f"scripts.openbind.profiling.{name}"
            providers[path] = ModuleType(path)
            setattr(providers[path], name, provider(dtype))
        with (
            patch.dict(sys.modules, providers),
            patch.object(module, "_PAIR_NORM_CROPS", (8,)),
            patch.object(module, "_pair_norm_device", return_value=True),
            patch.object(layer, "_fused", wraps=layer._fused) as fused,
            patch.object(layer, "_direct", wraps=layer._direct) as direct,
        ):
            for dtype in (torch.bfloat16, torch.float32):
                for transpose in (True, False):
                    x = torch.randn(1, 8, 8, 128, dtype=dtype)
                    if transpose:
                        x = x.transpose(1, 2)
                    x.requires_grad_()
                    dy = torch.randn_like(x)
                    fused.reset_mock()
                    direct.reset_mock()
                    expected = gradients(original, x, dy)
                    actual = gradients(layer, x, dy)
                    for a, e in zip(actual, expected, strict=True):
                        self.assertEqual(a.dtype, e.dtype)
                        self.assertTrue(torch.equal(a, e))
                    # Forward, nonreentrant recomputation and no-grad recycle.
                    with torch.no_grad():
                        self.assertTrue(torch.equal(layer(x), actual[0]))
                    self.assertEqual(fused.call_count, 3)
                    self.assertEqual(
                        direct.call_count, 3 if dtype == torch.bfloat16 else 0
                    )
                    for call in fused.call_args_list:
                        self.assertEqual(call.args[0].data_ptr(), x.data_ptr())
                        self.assertEqual(call.args[0].stride(), x.stride())
            fused.reset_mock()
            direct.reset_mock()
            bf16 = x.bfloat16()
            for bad in (bf16[:, :7], x.half()):
                self.assertTrue(torch.equal(layer(bad), original(bad)))
            self.assertTrue(torch.equal(layer.eval()(bf16), original(bf16)))
            fused.assert_not_called()
            direct.assert_not_called()

    @unittest.skipUnless(os.getenv("OF3_PAIR_NORM_H100") == "1", "Opt-in H100 check")
    def test_h100_autocast_and_checkpoint(self):
        with torch.random.fork_rng(devices=[0]), torch.cuda.device(0):
            torch.cuda.manual_seed(42)
            for n in (384, 640, 768):
                self.check_layouts("cuda", n, simulate=False)
