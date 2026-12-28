"""Offline layout and binding checks for the 9526 projection route."""

import hashlib
import importlib.util
import json
import os
import unittest
from collections import Counter
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind.profiling import head_eligibility as guard

HERE = Path(__file__).parent


class Evidence(unittest.TestCase):
    def test_live_shapes_and_kernel(self):
        evidence = HERE.parents[2] / "docs/research/profiling/hopper-20261225"
        layouts = json.loads((evidence / "pair-layout-768.json").read_bytes())
        counts = Counter()
        for row in layouts["layout"]["records"]:
            if row["edge"] != "out" or row["site"] not in (
                "tri_att_start.layer_norm",
                "tri_att_end.layer_norm",
            ):
                continue
            family = row["family"]
            self.assertEqual(
                row["dtype"], "float32" if family == "confidence" else "bfloat16"
            )
            self.assertEqual(row["shape"], [1, 768, 768, 128])
            self.assertEqual(row["stride"], [75497472, 98304, 128, 1])
            counts[family] += row["count"]
        self.assertEqual(counts, dict(msa=24, trunk=288, confidence=16))
        proof = json.loads((evidence / "head-projection-768.json").read_bytes())
        self.assertEqual(proof["job_id"], 9526)
        pack = proof["records"][0]["control_pack"]
        self.assertEqual(pack["adapter_sha256"], guard._ADAPTER)
        self.assertEqual(pack["forward_sha256"], guard._FORWARD)
        self.assertEqual(pack["source_stride"], [75497472, 98304, 32, 128, 1])
        self.assertEqual(guard.CONFIG, "m64n128k128")
        for file, pin in (
            (HERE / "head_projection.py", guard._KERNEL),
            (HERE.parent / "turbo.py", guard._ROUTER),
        ):
            self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), pin)


@unittest.skipUnless(
    all(importlib.util.find_spec(m) for m in ("torch", "triton", "gemmi")),
    "Requires the project runtime",
)
class Binding(unittest.TestCase):
    def setUp(self):
        import torch

        from openfold3.core.model.primitives.attention import Attention
        from scripts.openbind.profiling import head_projection

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(45)
        self.op = head_projection
        self.api, self.adapter = object(), SimpleNamespace()
        self.enterContext(
            patch.object(guard, "_runtime", return_value=(self.api, self.adapter))
        )
        self.enterContext(patch.object(self.op, "_device"))
        self.enterContext(patch.object(self.op, "SIZE", 8))
        self.mha = Attention(128, 128, 128, 32, 4)
        self.x = torch.randn(1, 8, 8, 128).bfloat16().requires_grad_()

    def test_markers_dispatch_and_scope(self):
        import torch

        from openfold3.core.model.latent.base_blocks import PairBlock
        from openfold3.core.model.layers.triangular_attention import TriangleAttention
        from openfold3.core.model.primitives.attention import Attention
        from scripts.openbind import turbo
        from scripts.openbind.dispatch import DispatchCounts

        def blank(cls):
            module = cls.__new__(cls)
            torch.nn.Module.__init__(module)
            return module

        model = torch.nn.Module()
        model._turbo_backend = "turbo"
        seen = []
        for family, path, n in guard.STACKS:
            obj = model
            for part in path.split("."):
                obj.add_module(part, torch.nn.Module())
                obj = getattr(obj, part)
            obj.blocks = torch.nn.ModuleList()
            for _ in range(n):
                block = torch.nn.Module()
                obj.blocks.append(block)
                pair = block.pair_stack = blank(PairBlock)
                for name in ("tri_att_start", "tri_att_end"):
                    layer = blank(TriangleAttention)
                    setattr(pair, name, layer)
                    mha = layer.mha = blank(Attention)
                    mha.forward = turbo._attention(mha, self.api, None)
                    seen.append((family, mha))
        model.unrelated = blank(Attention)
        self.assertEqual(len(seen), 112)
        dispatch = DispatchCounts(".")
        with patch.dict(os.environ, RUN_KEY=""):
            dispatch.on_train_start(SimpleNamespace(is_global_zero=True), None)
            with dispatch.stack:
                self.assertEqual(guard.sites(model), seen)
        layer = model.msa_module.blocks[0].pair_stack.tri_att_start
        forward = layer.forward

        @wraps(forward)
        def marker(*args, **kwargs):
            return forward(*args, **kwargs)

        with patch.object(layer, "forward", marker):
            self.assertEqual(guard.sites(model), seen)
        with (
            patch.object(layer.mha, "_prep_qkv", Mock()),
            self.assertRaises(ValueError),
        ):
            guard.sites(model)
        with (
            patch.object(layer.mha, "forward", seen[1][1].forward),
            self.assertRaises(ValueError),
        ):
            guard.sites(model)
        with (
            patch.object(model, "_turbo_backend", "other"),
            self.assertRaises(ValueError),
        ):
            guard.sites(model)
        with self.assertRaises(ValueError):
            guard.sites(model, 384)
        layer.mha = seen[1][1]
        with self.assertRaises(ValueError):
            guard.sites(model)

    def test_hooks_and_layout(self):
        import torch

        x, m = self.x, self.mha
        self.assertTrue(guard.eligible(m, x, x, False))
        with (
            m.register_forward_pre_hook(lambda *args: None, with_kwargs=True),
            patch.object(m, "_prep_qkv", Mock()),
        ):
            self.assertTrue(guard.eligible(m, x, x, False))
        for bad in (x.transpose(1, 2), x.float(), x[:, :4], x._neg_view()):
            self.assertFalse(guard.eligible(m, bad, bad, False))
        self.assertFalse(guard.eligible(m, x, x.detach(), False))
        self.assertFalse(guard.eligible(m, x, x, True))
        for layer, name, value in (
            (m, "c_hidden", 16),
            (m.linear_q, "weight", m.linear_k.weight),
            (m.linear_k, "bias", torch.nn.Parameter(torch.ones(128))),
            (m.linear_v, "precision", torch.bfloat16),
            (m.linear_v, "training", False),
            (m.linear_q, "weight", torch.nn.Parameter(m.linear_q.weight.bfloat16())),
            (m.linear_q, "forward", Mock()),
        ):
            with self.subTest(name=name), patch.object(layer, name, value):
                self.assertFalse(guard.eligible(m, x, x, False))
        for register in (
            m.linear_k.register_forward_pre_hook,
            m.linear_q.register_forward_hook,
            m.linear_v.register_full_backward_hook,
            torch.nn.modules.module.register_module_forward_hook,
        ):
            with register(lambda *args: None):
                self.assertFalse(guard.eligible(m, x, x, False))
                with self.assertRaisesRegex(ValueError, "ineligible"):
                    guard.project(m, x, x, False)

    def test_route(self):
        import torch

        x, m = self.x, self.mha
        seen, counts = [], Counter()

        def launch(t, w, out, config):
            self.assertEqual(config, "m64n128k128")
            seen.append(w)
            y = torch.nn.functional.linear(t, w)
            out.copy_(y.view(1, 8, 8, 4, 32).transpose(-2, -3))

        stock = Mock(wraps=m._prep_qkv)
        state = torch.get_rng_state()
        with patch.object(self.op, "_launch", launch):
            ys = guard.route("trunk", m, stock, counts, x, x, False)
            self.assertEqual(len(seen), 3)
            stock.assert_not_called()
            self.assertTrue(all(y.is_contiguous() for y in ys))
            self.assertEqual(len({y.data_ptr() for y in ys}), 3)
            for t, y in zip(m._prep_qkv(x, x, False), ys, strict=True):
                self.assertTrue(torch.equal(t, y))
            params = [m.linear_q.weight, m.linear_k.weight, m.linear_v.weight]
            dy = [torch.ones_like(y) for y in ys]
            grads = torch.autograd.grad(ys, [x, *params], dy)
            self.assertEqual(grads[0].dtype, torch.bfloat16)
            self.assertTrue(all(g.dtype == torch.float32 for g in grads[1:]))
            with torch.no_grad():
                guard.project(m, x, x, False)
                fp32 = x.float()
                guard.route("confidence", m, stock, counts, fp32, fp32, False)
                guard.route("trunk", m, stock, counts, x, x)
                guard.route("msa", m, stock, counts, x, x.clone(), False)
            self.assertEqual(stock.call_count, 3)
            self.assertEqual(len(seen), 6)
            self.assertEqual(counts, dict(direct=1, stock=3))
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
        with (
            patch.object(self.op, "_launch", side_effect=RuntimeError("failure")),
            self.assertRaisesRegex(RuntimeError, "failure"),
        ):
            guard.route("msa", m, stock, counts, x, x, False)
        self.assertEqual(stock.call_count, 3)

    def test_pack_contract(self):
        import torch

        # Simulate disjoint allocations with metadata only.
        def tensor(index, shape):
            t = torch.empty(shape, device="meta", dtype=torch.bfloat16)
            if index < 3:
                t = t.transpose(-2, -3)
            t.data_ptr = lambda: (index + 1) * 2**30
            return t

        xs = tuple(tensor(i, (1, 768, 768, 4, 32)) for i in range(3))
        ys = tuple(tensor(i, (768, 4, 768, 32)) for i in range(3, 6))
        gather = Mock(return_value=ys)
        self.adapter._PackQKV = SimpleNamespace(apply=gather)
        packed = guard.pack(*xs)
        gather.assert_called_once_with(*xs, 768, 4, 768, 32)
        self.assertTrue(
            all(y.is_contiguous() and y.shape == xs[0].shape for y in packed)
        )
        for bad in (xs[1], xs[0].contiguous(), xs[0].float()):
            with self.assertRaisesRegex(ValueError, "producer"):
                guard.pack(bad, xs[1], xs[2])
        gather.return_value = (ys[0], ys[0], ys[1])
        with self.assertRaisesRegex(ValueError, "gather"):
            guard.pack(*xs)


if __name__ == "__main__":
    unittest.main()
