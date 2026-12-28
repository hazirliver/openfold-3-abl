"""Synthetic CPU probe for the scalar reads in the 9359 sampling trace.

The test makes no changes to training. Prepare the optional mask on CPU
before transfer and the schedule flags once outside the toy sampler. A real
timing test must charge that work and validate actual input layouts first.
"""

import importlib.util
import random
import unittest
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import patch

from scripts.openbind.profiling.sampler_schedule import stage_flags, with_flags

NAMES = ("mask", "flags", "gather")


def stage_mask(torch, batch):
    """Use only knowledge available in the CPU batch. Leave the caller unchanged."""
    mask = batch.get("cyclic_mask")
    if mask is None or mask.device.type != "cpu" or bool(torch.any(mask)):
        return batch
    return {k: v for k, v in batch.items() if k != "cyclic_mask"}


@unittest.skipUnless(
    all(importlib.util.find_spec(k) for k in ("torch", "numpy", "pytorch_lightning")),
    "Requires the training environment",
)
class SamplerFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import torch

        from scripts.openbind.profiling import check_denoise_graph as bench

        cls.torch, cls.bench, cls.np = torch, bench, np
        cls.addClassCleanup(random.setstate, random.getstate())
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        cls.addClassCleanup(np.random.set_state, np.random.get_state())
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        random.seed(42)
        torch.manual_seed(42)
        np.random.seed(42)
        cls.config = deepcopy(bench.model_config.architecture)
        cls.config.diffusion_module.diffusion_transformer.no_blocks = 1
        cls.model = bench.stock.SampleDiffusion(
            **cls.config.sample_diffusion,
            diffusion_module=bench.stock.DiffusionModule(
                config=cls.config.diffusion_module
            ),
        ).train()
        with torch.no_grad():
            for layer in cls.model.modules():
                if isinstance(layer, torch.nn.Linear):
                    layer.weight.normal_(std=layer.in_features**-0.5)


class SamplerStaging(SamplerFixture):
    def _run(self, inputs, arms):
        torch, bench = self.torch, self.bench
        events = Counter()

        class Monitor(bench.TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func == torch.ops.aten._local_scalar_dense.default:
                    events[str(args[0].dtype)] += 1
                if func == torch.ops.aten.repeat_interleave.Tensor:
                    events["repeat"] += 1
                return func(*args, **(kwargs or {}))

        torch.manual_seed(973)
        random.seed(973)
        self.np.random.seed(973)
        versions = [p._version for p in self.model.parameters()]
        with torch.no_grad(), ExitStack() as ctx:
            batch = inputs["batch"]
            if "mask" in arms:
                batch = stage_mask(torch, batch)
            if "flags" in arms:
                ctx.enter_context(
                    patch.object(
                        self.model,
                        "_sample_rollout",
                        with_flags(bench.stock, self.model, inputs["noise_schedule"]),
                    )
                )
            if "gather" in arms:
                ctx.enter_context(
                    patch.object(
                        bench.atom,
                        "broadcast_token_feat_to_atoms",
                        bench.gather_from(batch),
                    )
                )
            with Monitor():
                out = self.model(**dict(inputs, batch=batch))
        state = self.np.random.get_state()
        rng = (
            torch.get_rng_state().numpy().tobytes(),
            random.getstate(),
            state[0],
            state[1].tobytes(),
            *state[2:],
        )
        self.assertEqual(versions, [p._version for p in self.model.parameters()])
        self.assertTrue(torch.isfinite(out).all())
        self.assertGreater(out.norm().item(), 0.0)
        return out, rng, events

    def _compare(self, data, steps):
        torch = self.torch
        original = data["batch"]
        mask = original["cyclic_mask"]
        self.assertFalse(mask.any())
        sizes = {
            k: v._version for k, v in original.items() if isinstance(v, torch.Tensor)
        }
        stock, rng, events = self._run(data, ())
        self.assertEqual(events["torch.bool"], 1 + steps)
        self.assertEqual(events["torch.int32"], steps)
        self.assertEqual(events["repeat"], steps)
        for arms in (("mask",), ("flags",), ("gather",), NAMES):
            with self.subTest(arms=arms):
                value, state, seen = self._run(data, arms)
                self.assertEqual(
                    seen["torch.bool"],
                    int("mask" not in arms) + steps * int("flags" not in arms),
                )
                count = steps * int("gather" not in arms)
                self.assertEqual((seen["torch.int32"], seen["repeat"]), (count, count))
                self.assertEqual(seen["torch.int64"], events["torch.int64"])
                self.assertEqual(state, rng)
                self.assertEqual((value.dtype, value.shape), (stock.dtype, stock.shape))
                self.assertTrue(
                    torch.equal(
                        value.contiguous().view(torch.uint8),
                        stock.contiguous().view(torch.uint8),
                    )
                )
                self.assertIs(original["cyclic_mask"], mask)
                self.assertEqual(sizes, {k: original[k]._version for k in sizes})

    def test_two_sizes_and_padding(self):
        for tokens in (12, 18):
            with self.subTest(tokens=tokens):
                self._compare(
                    self.bench.sample(self.config, tokens, "cpu", steps=20), 20
                )

    def test_mask_fallbacks(self):
        batch = {}
        self.assertIs(stage_mask(self.torch, batch), batch)
        for tensor in (
            self.torch.tensor([False, True]),
            self.torch.empty(2, device="meta"),
        ):
            batch = dict(cyclic_mask=tensor)
            self.assertIs(stage_mask(self.torch, batch), batch)

    def test_branch_boundaries(self):
        torch = self.torch
        threshold = self.model.gamma_min
        for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            mid = torch.tensor(threshold, dtype=dtype)
            up = torch.nextafter(mid, torch.full_like(mid, float("inf")))
            down = torch.nextafter(mid, torch.full_like(mid, -float("inf")))
            sample = torch.stack((mid, down, mid, up))
            self.assertEqual(
                stage_flags(sample, threshold),
                tuple(bool(v > threshold) for v in sample[1:]),
            )
            self.assertEqual(stage_flags(sample, threshold), (False, False, True))

    def test_stale_decisions(self):
        schedule = self.torch.arange(4, dtype=self.torch.float32)
        staged = with_flags(self.bench.stock, self.model, schedule)
        with self.assertRaisesRegex(ValueError, "Stale"):
            staged(noise_schedule=schedule.clone())
        with (
            patch.object(self.model, "gamma_min", self.model.gamma_min + 1),
            self.assertRaisesRegex(ValueError, "Stale"),
        ):
            staged(noise_schedule=schedule)
        schedule.add_(0.125)
        with self.assertRaisesRegex(ValueError, "Stale"):
            staged(noise_schedule=schedule)


if __name__ == "__main__":
    unittest.main()
