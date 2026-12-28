"""Strict receipt checks plus small non-reentrant CPU checkpoint rehearsals."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import verify_head_projection as trial


def example(rank=0, step=201):
    cycles = (1, 3, 1, 2, 1)[step - 201]
    first, second, third = trial.positions(rank, step)
    calls = 104 * (cycles + 2)
    return dict(
        version=1,
        crop=768,
        rank=rank,
        step=step,
        first=first,
        second=second,
        third=third,
        sites=104,
        recycles=cycles,
        msa=8 * (cycles + 2),
        trunk=96 * (cycles + 2),
        confidence_fp32=16,
        no_grad=104 * cycles,
        forward=104,
        recompute=104,
        mask_checks=calls + 16,
        activation_bf16=calls,
        weight_fp32=3 * calls,
        verified_outputs=3 * calls,
        dense_upstream=312,
        sampled=3,
        sampled_upstream=9,
        detached_outputs=9,
        verified_dx=3,
        verified_dw=9,
        rng_checks=calls + 3,
        retained_bytes=1812529152,
        peak_allocated_bytes=51 * 2**30,
        forward_autocast=calls,
        backward_autocast=0,
        sampled_backward_autocast=0,
    )


class Receipts(unittest.TestCase):
    def test_sampling(self):
        selected = []
        for rank in range(8):
            for step in range(201, 206):
                proof = example(rank, step)
                self.assertIs(trial.validate(proof, rank=rank, step=step), proof)
                selected.extend(trial.positions(rank, step))
        self.assertEqual(len(selected), 120)
        self.assertEqual(set(selected), set(range(104)))

    def test_precision(self):
        row = example() | dict(
            forward_autocast=0, backward_autocast=312, sampled_backward_autocast=3
        )
        self.assertIs(trial.validate(row), row)
        with self.assertRaises(ValueError):
            trial.validate(row | {"sampled_backward_autocast": 2})
        with self.assertRaises(ValueError):
            trial.validate(example() | {"sampled_backward_autocast": 1})

    def test_rejections(self):
        proof = example()
        for key, value in proof.items():
            for bad in (False, float(value), -1):
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    trial.validate(proof | {key: bad})
        for bad in (dict(crop=384), dict(rank=1), dict(step=202), dict(step=True)):
            with self.assertRaises(ValueError):
                trial.validate(proof, **bad)
        for bad in (
            dict(forward=103),
            dict(verified_dw=8),
            dict(mask_checks=312),
            dict(first=2),
            dict(sites=103),
            dict(peak_allocated_bytes=79 * 2**30),
            dict(grad=0),
            dict(retained_bytes=0),
            dict(recycles=2),
            dict(confidence_fp32=8),
            dict(backward_autocast=313),
        ):
            with self.assertRaises(ValueError):
                trial.validate(proof | bad)
        for key in proof:
            with self.assertRaises(ValueError):
                trial.validate({k: v for k, v in proof.items() if k != key})


@unittest.skipUnless(
    all(find_spec(m) for m in ("torch", "triton", "gemmi")),
    "requires torch and project runtime",
)
class TestLiveCPU(unittest.TestCase):
    """All bound sites, scaled to four rows. CPU linear replaces Triton."""

    def setUp(self):
        import torch

        from scripts.openbind.profiling import head_projection as op

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(73)
        self.torch = torch
        self.n = n = 4
        self.op = op
        self.enterContext(patch.object(op, "_device"))
        self.enterContext(patch.object(op, "SIZE", n))

        def layout(x, w):
            y = torch.nn.functional.linear(x, w.to(x.dtype))
            return y.view(1, n, n, 4, 32).transpose(-2, -3)

        def launch(x, w, out, cfg):
            self.assertEqual(cfg, "m64n128k128")
            out.copy_(layout(x, w))

        self.enterContext(patch.object(op, "_launch", launch))

        class Pack(torch.autograd.Function):
            @staticmethod
            def forward(ctx, q, k, v, *shape):
                return tuple(t.contiguous().view(shape) for t in (q, k, v))

            @staticmethod
            def backward(ctx, *grads):
                return (*(t.unsqueeze(0) for t in grads), None, None, None, None)

        original = op.reference

        def reference(*args):
            # Limit the module stub to the lazy TPF import. Restoring a global
            # sys.modules snapshot across checkpoint() drops native imports.
            with patch.dict(
                "sys.modules",
                {"turbopairformer._triangle_attention": SimpleNamespace(_PackQKV=Pack)},
            ):
                return original(*args)

        self.enterContext(patch.object(op, "reference", reference))

        def pack(q, k, v):
            return tuple(t.view_as(q) for t in Pack.apply(q, k, v, n, 4, n, 32))

        class MHA(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear_q, self.linear_k, self.linear_v = (
                    torch.nn.Linear(128, 128, bias=False) for _ in range(3)
                )

            def _prep_qkv(self, q_x, kv_x, apply_scale=True):
                assert not apply_scale
                return tuple(
                    layout(q_x, l.weight)
                    for l in (self.linear_q, self.linear_k, self.linear_v)
                )

            def forward(self, q_x, kv_x, **kwargs):
                result = self._prep_qkv(q_x, kv_x, apply_scale=False)
                return sum(t.square().sum() for t in pack(*result))

        self.mha = MHA
        self.eligibility = SimpleNamespace(
            pack=pack,
            eligible=lambda m, x, y, scale: (
                x.dtype == torch.bfloat16 and x is y and not scale
            ),
        )
        self.tracker = trial._Tracker(
            torch.device("cpu"), n, 0, 201, self.eligibility, op
        )
        self.addCleanup(self.tracker.remove)
        self.mask = torch.zeros((1, n, 1, 1, n))
        self.mask[..., -1] = -1e9
        self.x = torch.randn(1, n, n, 128).bfloat16().requires_grad_()

    def invoke(self, m, x):
        torch = self.torch
        bias = x[..., :4].permute(0, 3, 1, 2).unsqueeze(1)
        return m(
            q_x=x,
            kv_x=x,
            biases=[self.mask, bias],
            use_cueq_triangle_kernels=x.dtype == torch.float32,
        )

    def test_passive_with_checkpoint(self):
        from torch.utils.checkpoint import checkpoint

        torch = self.torch
        layers = [self.mha() for _ in trial.FAMILIES]
        inputs = (self.x, *layers[0].parameters())
        baseline = self.invoke(layers[0], self.x)
        expected = torch.autograd.grad(baseline, inputs)
        for i, m in enumerate(layers):
            self.tracker.bind(i, m)
        state = torch.get_rng_state()
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            for m in layers[:104]:
                self.invoke(m, self.x.detach())
        for i, m in enumerate(layers):
            x = self.x.detach().clone().requires_grad_() if i else self.x
            if i >= 104:
                x = x.float()
            with torch.autocast("cpu", enabled=i < 104, dtype=torch.bfloat16):
                value = checkpoint(self.invoke, m, x, use_reentrant=False)
            value.backward()
            if not i:
                self.assertTrue(torch.equal(value, baseline))
                for t, g in zip(inputs, expected, strict=True):
                    self.assertTrue(torch.equal(t.grad, g))
        with torch.no_grad():
            layers[0].linear_q.weight.add_(1)
            self.assertFalse(
                torch.equal(
                    self.tracker.samples[0]["inputs"][1], layers[0].linear_q.weight
                )
            )
        row = self.tracker.close()
        self.assertEqual(
            row,
            example()
            | dict(
                crop=4,
                retained_bytes=trial._retained(4),
                peak_allocated_bytes=trial._retained(4),
            ),
        )
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        self.assertFalse(self.tracker.samples)
        self.assertTrue(
            all("_prep_qkv" not in vars(m) and not m._forward_pre_hooks for m in layers)
        )
        with self.assertRaises(ValueError):
            self.tracker.close()

    def test_rng_mask_layout_and_abort(self):
        torch = self.torch
        m = self.mha()
        self.tracker.bind(0, m)
        self.mask.fill_(1)
        with self.assertRaisesRegex(ValueError, "additive mask"):
            self.invoke(m, self.x)
        self.mask.zero_()
        with (
            patch.object(self.eligibility, "eligible", return_value=False),
            self.assertRaisesRegex(ValueError, "unsupported layout"),
        ):
            self.invoke(m, self.x)
        project = self.op.project

        def corrupt(*args):
            torch.rand(1)
            return project(*args)

        with (
            patch.object(self.op, "project", corrupt),
            self.assertRaisesRegex(ValueError, "RNG"),
        ):
            self.invoke(m, self.x)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.tracker.close()
        self.assertFalse(m._forward_pre_hooks)
        self.assertNotIn("_prep_qkv", vars(m))

    def test_reject_wrong_vjp_and_signed_zero(self):
        torch = self.torch
        m = self.mha()
        sample = dict(
            forward=True,
            backward=True,
            inputs=(self.x.detach(), *(p.detach() for p in m.parameters())),
        )
        sample.update({i: torch.randn(self.tracker.shape).bfloat16() for i in range(3)})
        self.tracker._replay(sample)
        project = self.op.project

        def bad(*args):
            args[1].register_hook(lambda grad: -grad)
            return project(*args)

        with (
            patch.object(self.op, "project", bad),
            self.assertRaisesRegex(ValueError, "verified_dw"),
        ):
            self.tracker._replay(sample)
        z = torch.zeros(1)
        with self.assertRaisesRegex(ValueError, "bits"):
            trial._equal(torch, z, -z, "bits")
        sample[0].zero_()
        sample[1].zero_()
        sample[2].zero_()
        with self.assertRaisesRegex(ValueError, "empty upstream"):
            self.tracker._replay(sample)
