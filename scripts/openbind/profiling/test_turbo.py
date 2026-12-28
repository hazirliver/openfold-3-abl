"""Exercise OF3's actual triangle modules, including gradients and fallbacks."""

import importlib.util
import unittest
from collections import Counter
from copy import deepcopy

READY = all(importlib.util.find_spec(x) for x in ("torch", "turbopairformer"))
if READY:
    import torch
    import turbopairformer as api

    from openfold3.core.model.layers.triangular_attention import TriangleAttention
    from openfold3.core.model.layers.triangular_multiplicative_update import (
        TriangleMultiplicativeUpdate,
    )
    from scripts.openbind import turbo


@unittest.skipUnless(READY, "Install the TurboPairFormer test environment")
class TurboTest(unittest.TestCase):
    def test_cpu_fallback(self):
        for layer, wrap, name in (
            (TriangleAttention(32, 16, 2).mha, turbo._attention, "turbo_attention"),
            (TriangleMultiplicativeUpdate(32, 32), turbo._multiply, "turbo_trimul"),
        ):
            x = torch.randn(1, 8, 8, 32)
            args = (
                (x, x, [torch.zeros(1, 8, 1, 1, 8), torch.zeros(1, 1, 2, 8, 8)])
                if name == "turbo_attention"
                else (x, None)
            )
            calls = []
            fn = wrap(layer, api, calls.append)
            torch.testing.assert_close(fn(*args), layer(*args))
            self.assertEqual(calls, [name + "_fallback"])
            layer.eval()
            torch.testing.assert_close(fn(*args), layer(*args))
            self.assertEqual(len(calls), 1)

    @unittest.skipUnless(READY and torch.cuda.is_available(), "Requires H100")
    def test_hopper(self):
        torch.manual_seed(42)
        torch.set_float32_matmul_precision("high")
        for n in (128, 384):
            mask = torch.ones(1, n, n, device="cuda")
            mask[:, :, -4:] = 0
            mask[:, -4:, :] = 0
            for orientation in (True, False):
                for layer, name in (
                    (
                        TriangleAttention(128, 32, 4, starting=orientation),
                        "turbo_attention",
                    ),
                    (
                        TriangleMultiplicativeUpdate(128, 128, _outgoing=orientation),
                        "turbo_trimul",
                    ),
                ):
                    layer = layer.cuda()
                    with torch.no_grad():
                        for p in layer.parameters():
                            if p.ndim == 2:
                                p.normal_(std=0.08)
                    other = deepcopy(layer)
                    counts = Counter()
                    turbo.install(
                        other, "turbo", lambda k, counts=counts: counts.update([k])
                    )
                    other.load_state_dict(layer.state_dict(), strict=True)
                    x = torch.randn(
                        1,
                        n,
                        n,
                        128,
                        device="cuda",
                        dtype=torch.bfloat16,
                        requires_grad=True,
                    )
                    upstream = torch.randn_like(x) * mask[..., None]

                    def compute(module, x=x, mask=mask, upstream=upstream):
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out = module(x, mask=mask)
                        grads = torch.autograd.grad(
                            out, (x, *module.parameters()), upstream
                        )
                        return [out.detach() * mask[..., None], *grads]

                    stock = compute(layer)
                    actual = compute(other)
                    self.assertEqual(counts, {name: 1})
                    for _ in range(4):
                        for a, b in zip(actual, compute(other), strict=True):
                            self.assertTrue(torch.equal(a, b))
                    errors = {}
                    for key, a, b in zip(
                        ["output", "input", *dict(layer.named_parameters())],
                        stock,
                        actual,
                        strict=True,
                    ):
                        self.assertTrue(torch.isfinite(b).all())
                        errors[key] = (a.float() - b.float()).norm().item() / max(
                            a.float().norm().item(), 1e-6
                        )
                    print(name, n, orientation, errors, flush=True)
                    # Broad smoke guard. Tight acceptance needs matched real inputs.
                    self.assertLess(errors["output"], 0.1)
                    self.assertLess(errors["input"], 0.1)
