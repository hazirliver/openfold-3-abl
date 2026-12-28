"""Synthetic receipt and live-hook checks for joint head projection parity."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import verify_head_joint as check


def example(rank=0, step=201):
    r = (1, 3, 1, 2, 1)[step - 201]
    calls = 104 * (r + 2)
    start = 8 * (step - 201) + rank
    sites = [(start + j) % 104 for j in (0, 35, 70)]
    return dict(
        version=1,
        crop=768,
        rank=rank,
        step=step,
        sites=104,
        recycles=r,
        first=sites[0],
        second=sites[1],
        third=sites[2],
        no_grad=104 * r,
        forward=104,
        recompute=104,
        msa=8 * (r + 2),
        trunk=96 * (r + 2),
        confidence_fp32=16,
        stock=16,
        direct=calls,
        mask_checks=calls + 16,
        head_major=3 * calls,
        dense_upstream=312,
        sampled=3,
        reverse=sum(i % 2 for i in sites),
        fp32_masks=3,
        rng_checks=calls + 6,
        stock_y=3,
        stock_dx=3,
        stock_dw=18,
        direct_y=3,
        direct_dx=3,
        direct_dw=18,
        retained_bytes=3 * (4 * 144 * 2**20 + 768 * 768 * 4 + 2 * 644 * 128 * 4),
        peak_allocated_bytes=52 * 2**30,
        transposed_dy=0,
        forward_autocast=calls,
        backward_autocast=0,
        sampled_backward_autocast=0,
    )


class TestJointProof(unittest.TestCase):
    def test_coverage(self):
        selected = set()
        for rank in range(8):
            for step in range(201, 206):
                row = example(rank, step)
                self.assertIs(check.validate(row, rank=rank, step=step), row)
                selected.update(row[k] for k in ("first", "second", "third"))
        self.assertEqual(selected, set(range(104)))
        for key in example():
            row = example()
            row.pop(key)
            with self.subTest(key=key), self.assertRaises(ValueError):
                check.validate(row)
            with self.assertRaises(ValueError):
                check.validate(example() | {key: False})

    def test_rejection(self):
        for bad in (dict(rank=1), dict(step=202), dict(crop=384)):
            with self.assertRaises(ValueError):
                check.validate(example(), **bad)
        for bad in (
            dict(verified_dx=3),
            dict(sites=105),
            dict(first=1),
            dict(recycles=0),
            dict(stock_dx=2),
            dict(direct_dw=17),
            dict(direct_y=2),
            dict(stock=17),
            dict(direct=313),
            dict(msa=23),
            dict(confidence_fp32=15),
            dict(forward_autocast=313),
            dict(backward_autocast=1),
            dict(sampled_backward_autocast=3),
            dict(peak_allocated_bytes=80 * 2**30),
            dict(fp32_masks=1),
            dict(transposed_dy=4),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check.validate(example() | bad)


@unittest.skipUnless(
    all(find_spec(m) for m in ("torch", "triton", "gemmi")), "requires project runtime"
)
class JointCPU(unittest.TestCase):
    """Rehearse both branches including the real _Head and replay code at N=4."""

    def setUp(self):
        import torch

        from scripts.openbind.profiling import (
            head_eligibility,
            head_joint_replay,
            head_projection,
        )

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(771)
        self.torch = torch
        n = 4

        def linear(x, w):
            with torch.autocast("cpu", enabled=False):
                return torch.nn.functional.linear(x, w.to(x.dtype))

        def launch(x, w, out, config):
            out.copy_(linear(x, w).view(1, n, n, 4, 32).transpose(-2, -3))

        class Attention(torch.autograd.Function):
            @staticmethod
            def forward(ctx, q, k, v, mask, flat, z, *metadata):
                ctx.save_for_backward(q)
                bias = flat[:, 0].transpose(1, 2).unsqueeze(-1)
                y = q + k + v + bias
                return y.transpose(-2, -3).contiguous()

            @staticmethod
            def backward(ctx, dy):
                (q,) = ctx.saved_tensors
                grad = dy.transpose(-2, -3).contiguous()
                assert q.shape == grad.shape
                dz = grad.sum(-1).transpose(1, 2).unsqueeze(1)
                return grad, grad, grad, None, None, dz, None, None

        class Pack(torch.autograd.Function):
            @staticmethod
            def forward(ctx, *views):
                return tuple(v.contiguous() for v in views)

            @staticmethod
            def backward(ctx, *grads):
                return grads

        def new_linear(width=128):
            layer = torch.nn.Linear(128, width, bias=False)
            layer.precision = None
            return layer

        class MHA(torch.nn.Module):
            def __init__(self):
                super().__init__()
                for name in "qkvgo":
                    setattr(self, "linear_" + name, new_linear())

            def _prep_qkv(self, q_x, kv_x, apply_scale=True):
                assert q_x is kv_x and not apply_scale
                return tuple(
                    linear(q_x, w.weight).view(1, n, n, 4, 32).transpose(-2, -3)
                    for w in (self.linear_q, self.linear_k, self.linear_v)
                )

            def forward(self, q_x, kv_x, biases, **kw):
                qkv = self._prep_qkv(q_x, kv_x, apply_scale=False)
                mask, z = biases
                out = Attention.apply(
                    *(v.reshape(1, n, 4, n, 32).contiguous() for v in qkv),
                    mask,
                    z.contiguous().detach(),
                    z,
                    (1,),
                    (1,),
                )
                gate = torch.sigmoid(linear(q_x, self.linear_g.weight))
                return linear(out.reshape_as(gate) * gate, self.linear_o.weight)

        class Layer(torch.nn.Module):
            def __init__(self, site):
                super().__init__()
                self.site = site
                self.linear_z = new_linear(4)
                self.mha = MHA()

            def forward(self, x, mask):
                x = x * 1
                z = linear(x, self.linear_z.weight)
                bias = z.permute(0, 3, 2, 1) if self.site % 2 else z.permute(0, 3, 1, 2)
                return self.mha(
                    q_x=x,
                    kv_x=x,
                    biases=[mask, bias.unsqueeze(1)],
                    use_cueq_triangle_kernels=self.site >= 104,
                )

        self.guard = head_eligibility
        self.Layer = Layer
        self.enterContext(patch.object(head_projection, "SIZE", n))
        self.enterContext(patch.object(head_projection, "_device"))
        self.enterContext(patch.object(head_projection, "_launch", launch))
        self.enterContext(patch.object(head_eligibility, "_runtime"))
        self.enterContext(patch.object(head_eligibility, "eligible", return_value=True))
        self.enterContext(patch.object(head_eligibility, "pack", Pack.apply))
        adapter = SimpleNamespace(
            validate_attention_policy=lambda: None,
            invocation_count=lambda: 0,
            distributed_execution_flag=lambda k: True,
            is_triangle_attention_supported=lambda *t: (True, ""),
            _TurboPairFormerTriangleAttention=Attention,
        )

        def evaluate(*args, **kw):
            return head_joint_replay._evaluate(*args, **kw, n=n, adapter=adapter)

        self.tracker = check._Tracker(
            torch.device("cpu"),
            n,
            0,
            201,
            self.guard,
            SimpleNamespace(evaluate=evaluate),
        )
        self.addCleanup(self.tracker.remove)
        self.mask = torch.zeros(1, n, 1, 1, n)
        self.mask[..., -1] = -1e9
        self.x = torch.randn(1, n, n, 128).bfloat16()
        self.dy = torch.randn_like(self.x)

    def run_layer(self, i):
        from torch.utils.checkpoint import checkpoint

        torch = self.torch
        layer = self.Layer(i)
        self.tracker.bind(i, layer)
        active = i < 104
        x = self.x.detach().clone() if active else self.x.float()
        mask = self.mask if not i % 2 else self.mask.transpose(1, -1)
        dy = self.dy if not i % 2 else self.dy.transpose(1, 2)
        state = torch.get_rng_state()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=active):
            if active:
                with torch.no_grad():
                    layer(x, mask)
            y = checkpoint(layer, x.requires_grad_(), mask, use_reentrant=False)
        y.backward(dy.to(y.dtype))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        return layer

    def test_all_sites_checkpoint_and_cleanup(self):
        t = self.tracker
        layers = [self.run_layer(i) for i in range(112)]
        with self.torch.no_grad():
            layers[0].mha.linear_q.weight.add_(1)
        self.assertFalse(
            self.torch.equal(
                layers[0].mha.linear_q.weight, t.samples[0]["params"]["linear_q.weight"]
            )
        )
        result = t.close()
        self.assertEqual(
            result,
            example()
            | dict(
                crop=4,
                retained_bytes=check._kept(4, 3),
                peak_allocated_bytes=check._kept(4, 3),
                transposed_dy=1,
            ),
        )
        self.assertTrue(
            all(
                not m.mha._forward_hooks
                and not m.mha._forward_pre_hooks
                and "_prep_qkv" not in vars(m.mha)
                for m in layers
            )
        )
        self.assertFalse(t.samples)
        with self.assertRaises(ValueError):
            t.close()

    def test_error_diagnostics(self):
        self.run_layer(0)
        t = self.tracker
        s = t.samples[0]
        s["dx"].flatten()[0] += 1
        with self.assertRaisesRegex(ValueError, "stock dx bit mismatch .*max abs"):
            t._replay(0, s)
        s["dx"].flatten()[0] -= 1

    def test_direct_only_weight_mismatch(self):
        self.run_layer(0)
        t = self.tracker
        replay = t.op.evaluate

        def change(*args, **kw):
            y, dx, dw = replay(*args, **kw)
            if kw["direct"]:
                dw["linear_z.weight"].add_(1)
            return y, dx, dw

        t.op.evaluate = change
        with self.assertRaisesRegex(ValueError, "direct dw linear_z.weight .*max abs"):
            t._replay(0, t.samples[0])

    def test_fallback_and_abort(self):
        t = self.tracker
        layer = self.Layer(0)
        t.bind(0, layer)
        with (
            patch.object(self.guard, "eligible", return_value=False),
            self.torch.no_grad(),
            self.assertRaisesRegex(ValueError, "joint dispatch"),
        ):
            layer(self.x, self.mask)
        with self.assertRaisesRegex(ValueError, "joint samples"):
            t.close()
        self.assertNotIn("_prep_qkv", vars(layer.mha))
        self.assertFalse(layer.mha._forward_hooks)
        self.assertFalse(layer.mha._forward_pre_hooks)
