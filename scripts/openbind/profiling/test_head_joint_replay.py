"""Synthetic CPU replay against the original attention projection and gate."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.openbind.profiling import head_joint_replay as replay


class Contract(unittest.TestCase):
    def test_keys(self):
        self.assertEqual(
            replay.KEYS,
            (
                "linear_z.weight",
                "linear_q.weight",
                "linear_k.weight",
                "linear_v.weight",
                "linear_g.weight",
                "linear_o.weight",
            ),
        )


def adapter_fixture():
    """Replace only the two CUDA primitives. Keep a separate bias gradient edge."""
    import torch

    def attend(q, k, v, mask, bias):
        scores = q.float().matmul(k.float().transpose(-2, -1)) * (32**-0.5)
        p = (scores + bias.float() + mask.float()).softmax(-1)
        return p.matmul(v.float()).bfloat16().transpose(-2, -3).contiguous()

    class Attention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, mask, expanded, bias, target, source):
            assert target == source == (1,)
            assert mask.dtype == torch.float32 and mask.is_contiguous()
            assert expanded.is_contiguous() and not expanded.requires_grad
            assert bias.requires_grad and torch.equal(expanded, bias)
            ctx.save_for_backward(q, k, v, mask, expanded)
            return attend(q, k, v, mask, expanded)

        @staticmethod
        def backward(ctx, dy):
            q, k, v, mask, bias = ctx.saved_tensors
            with torch.enable_grad():
                leaves = [t.detach().requires_grad_() for t in (q, k, v, bias)]
                y = attend(*leaves[:3], mask, leaves[3])
            dq, dk, dv, db = torch.autograd.grad(y, leaves, dy)
            return (
                dq.contiguous(),
                dk.contiguous(),
                dv.contiguous(),
                None,
                None,
                db,
                None,
                None,
            )

    class Pack(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *values):
            assert all(t.transpose(-2, -3).is_contiguous() for t in values)
            return tuple(t.contiguous() for t in values)

        @staticmethod
        def backward(ctx, *grad):
            return grad

    return SimpleNamespace(
        _TurboPairFormerTriangleAttention=Attention,
        pack=Pack.apply,
        validate_attention_policy=lambda: None,
        distributed_execution_flag=lambda flag: flag == "TURBOPAIRFORMER_SR_SHADOW",
        invocation_count=lambda: 17,
        is_triangle_attention_supported=lambda *args: (True, ""),
    )


@unittest.skipUnless(
    all(find_spec(m) for m in ("torch", "triton", "gemmi")), "Needs project runtime"
)
class JointReplay(unittest.TestCase):
    def setUp(self):
        import torch

        from openfold3.core.model.layers.triangular_attention import TriangleAttention
        from scripts.openbind import turbo
        from scripts.openbind.profiling import head_eligibility, head_projection

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(752)
        self.n = n = 8
        self.x = torch.randn(1, n, n, 128).bfloat16()
        self.dy = torch.randn_like(self.x)
        self.mask = torch.ones(1, n, n)
        self.mask[:, :5, -2:] = 0
        self.layer = layer = TriangleAttention(128, 32, 4)
        layer.layer_norm = torch.nn.Identity()
        self.adapter = adapter_fixture()
        self.params = {}
        self.leaves = []
        for k in replay.KEYS:
            name = k.split(".")[0]
            module = getattr(layer if name == "linear_z" else layer.mha, name)
            self.assertIsNone(module.bias)
            with torch.no_grad():
                module.weight.normal_(0, 0.075)
            self.leaves.append(module.weight)
            self.params[k] = module.weight.detach().clone()

        def stock(q, k, v, *, res_mask, pair_bias):
            qkv = self.adapter.pack(q, k, v)
            y = self.adapter._TurboPairFormerTriangleAttention.apply(
                *qkv,
                res_mask.contiguous().float(),
                pair_bias.contiguous().detach(),
                pair_bias,
                (1,),
                (1,),
            )
            return y.view_as(y)

        self.adapter.turbo_attention = stock
        self.record = Mock()
        layer.mha.forward = turbo._attention(layer.mha, self.adapter, self.record)

        def launch(x, w, out, config):
            self.assertEqual(config, "m64n128k128")
            y = torch.nn.functional.linear(x, w)
            out.copy_(y.view(1, n, n, 4, 32).transpose(-2, -3))

        self.pack = self.enterContext(
            patch.object(head_eligibility, "pack", wraps=self.adapter.pack)
        )
        self.launch = self.enterContext(
            patch.object(head_projection, "_launch", side_effect=launch)
        )
        self.enterContext(patch.object(head_projection, "SIZE", n))
        self.enterContext(patch.object(head_projection, "_device"))

    def additive(self, mask):
        return (self.layer.inf * (mask - 1))[..., :, None, None, :]

    def run_replay(self, **kwargs):
        args = dict(
            x=self.x,
            mask=self.additive(self.mask),
            params=self.params,
            dy=self.dy,
            reverse=False,
            forward_amp=False,
            backward_amp=False,
            direct=False,
            adapter=self.adapter,
            n=self.n,
        )
        return replay._evaluate(**(args | kwargs))

    def test_equality(self):
        import torch

        for reverse, fwd, bwd in (
            (False, False, False),
            (True, True, False),
            (False, True, True),
            (True, False, True),
        ):
            with self.subTest(reverse=reverse, forward=fwd, backward=bwd):
                x = self.x.detach().requires_grad_()
                dy = self.dy.transpose(1, 2) if reverse else self.dy
                mask = self.mask.transpose(1, 2) if reverse else self.mask
                mask = mask.bfloat16() if bwd else mask
                with torch.autocast("cpu", enabled=fwd):
                    y = self.layer(x, mask=mask, transpose_bias=reverse)
                with torch.autocast("cpu", enabled=bwd):
                    grads = torch.autograd.grad(y, [x, *self.leaves], dy)
                self.assertTrue(all(g.count_nonzero().item() for g in grads))
                calls = self.record.call_count
                state = torch.get_rng_state()
                for direct in (False, True):
                    self.pack.reset_mock()
                    self.launch.reset_mock()
                    with torch.no_grad(), torch.autocast("cpu", enabled=not fwd):
                        value, dx, dw = self.run_replay(
                            mask=self.additive(mask),
                            dy=dy,
                            reverse=reverse,
                            forward_amp=fwd,
                            backward_amp=bwd,
                            direct=direct,
                        )
                        self.assertFalse(torch.is_grad_enabled())
                        self.assertEqual(torch.is_autocast_enabled("cpu"), not fwd)
                    self.assertEqual(self.record.call_count, calls)
                    self.assertEqual(self.launch.call_count, 3 * int(direct))
                    self.assertEqual(self.pack.call_count, int(not direct))
                    self.assertEqual(tuple(dw), replay.KEYS)
                    self.assertTrue(torch.equal(state, torch.get_rng_state()))
                    for a, b in zip(
                        (y, *grads), (value, dx, *dw.values()), strict=True
                    ):
                        self.assertFalse(b.requires_grad)
                        self.assertEqual((a.dtype, a.stride()), (b.dtype, b.stride()))
                        self.assertTrue(
                            torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                        )
                    self.assertTrue(all(w.grad is None for w in self.leaves))
                    self.assertTrue(all(w.grad is None for w in self.params.values()))

    def test_invalid_inputs(self):
        import torch

        for change in (
            dict(reverse=0),
            dict(direct=1),
            dict(forward_amp=1),
            dict(backward_amp=None),
            dict(x=self.x.float()),
            dict(x=self.x.transpose(1, 2)),
            dict(mask=self.mask),
            dict(mask=self.additive(self.mask).fill_(float("nan"))),
            dict(mask=self.additive(self.mask).fill_(1)),
            dict(dy=self.x),
            dict(dy=torch.zeros_like(self.dy)),
            dict(dy=self.dy[:, :1].expand_as(self.dy)),
            dict(dy=self.dy.float()),
            dict(dy=self.dy.detach().requires_grad_()),
            dict(params=self.params | {"linear_o.bias": torch.ones(128)}),
            dict(params=self.params | {"linear_z.weight": torch.ones(128, 128)}),
            dict(params=self.params | {"linear_g.weight": self.leaves[4]}),
            dict(
                params=self.params | {"linear_q.weight": self.params["linear_k.weight"]}
            ),
        ):
            with self.subTest(keys=list(change)), self.assertRaises(ValueError):
                self.run_replay(**change)
        with torch.inference_mode(), self.assertRaises(ValueError):
            self.run_replay()
        with self.assertRaisesRegex(ValueError, "768 H100"):
            replay.evaluate(
                self.x,
                self.additive(self.mask),
                self.params,
                self.dy,
                reverse=False,
                forward_amp=False,
                backward_amp=False,
                direct=True,
            )

    def test_policy_and_dispatch(self):
        import torch

        for name, mock in (
            ("distributed_execution_flag", Mock(return_value=False)),
            ("invocation_count", Mock(side_effect=[1, 2])),
            ("is_triangle_attention_supported", Mock(return_value=(False, ""))),
        ):
            with patch.object(self.adapter, name, mock), self.assertRaises(ValueError):
                self.run_replay()
        state = torch.get_rng_state()
        with (
            patch.object(
                self.adapter,
                "is_triangle_attention_supported",
                lambda *args: (bool(torch.rand(())), ""),
            ),
            self.assertRaisesRegex(ValueError, "RNG"),
        ):
            self.run_replay()
        self.assertTrue(torch.equal(state, torch.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
