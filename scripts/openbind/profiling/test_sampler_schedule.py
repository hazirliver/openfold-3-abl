"""CPU replay and invalidation checks for the opt-in profiling adapter."""

import importlib.util
import random
import unittest
from copy import deepcopy
from unittest.mock import patch

from scripts.openbind.profiling import sampler_schedule as probe


@unittest.skipUnless(
    all(importlib.util.find_spec(k) for k in ("torch", "numpy", "pytorch_lightning")),
    "Requires the training environment",
)
class SamplerSchedule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import torch

        from openfold3.projects.of3_all_atom import model
        from scripts.openbind.profiling import check_denoise_graph as bench

        cls.bench, cls.model = bench, model
        cls.torch, cls.np = torch, np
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
        cls.sampler = bench.stock.SampleDiffusion(
            **cls.config.sample_diffusion,
            diffusion_module=bench.stock.DiffusionModule(
                config=cls.config.diffusion_module
            ),
        ).train()
        with torch.no_grad():
            for layer in cls.sampler.modules():
                if isinstance(layer, torch.nn.Linear):
                    layer.weight.normal_(std=layer.in_features**-0.5)

    def setUp(self):
        self.cache = probe.ScheduleCache(self.sampler)
        self.kw = dict(
            no_rollout_steps=20,
            **self.config.noise_schedule,
            device=self.torch.device("cpu"),
            dtype=self.torch.float32,
        )

    def _run(self, inputs):
        torch = self.torch
        reads = []

        class Monitor(self.bench.TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func == torch.ops.aten._local_scalar_dense.default:
                    reads.append(args[0].dtype)
                return func(*args, **(kwargs or {}))

        torch.manual_seed(973)
        random.seed(973)
        self.np.random.seed(973)
        with torch.no_grad():
            schedule = self.model.create_noise_schedule(**self.kw)
            version = schedule._version
            with Monitor():
                out = self.sampler(**dict(inputs, noise_schedule=schedule))
        self.assertEqual(schedule._version, version)
        self.assertTrue(torch.isfinite(out).all())
        self.assertGreater(out.norm().item(), 0)
        state = self.np.random.get_state()
        rng = (
            torch.get_rng_state().numpy().tobytes(),
            random.getstate(),
            state[0],
            state[1].tobytes(),
            *state[2:],
        )
        return schedule, out, rng, reads.count(torch.bool)

    def test_cold_reference_and_hit(self):
        torch, cache = self.torch, self.cache
        data = self.bench.sample(self.config, 12, "cpu", steps=20)
        versions = [p._version for p in self.sampler.parameters()]
        with (
            cache.install(),
            patch.object(probe, "stage_flags", wraps=probe.stage_flags) as stage,
        ):
            cold = self._run(data)
            with cache.reference():
                ref, expected, state, reads = self._run(data)
            warm = self._run(data)
            stage.assert_called_once()
        self.assertEqual(cache.counts, dict(builds=1, hits=1, staged=2))
        self.assertIs(cold[0], warm[0])
        self.assertIsNot(ref, cold[0])
        for schedule, out, rng, observed in (cold, warm):
            self.assertTrue(
                torch.equal(schedule.view(torch.uint8), ref.view(torch.uint8))
            )
            self.assertEqual((out.shape, out.dtype), (expected.shape, expected.dtype))
            self.assertTrue(
                torch.equal(
                    out.contiguous().view(torch.uint8),
                    expected.contiguous().view(torch.uint8),
                )
            )
            self.assertEqual(state, rng)
            self.assertEqual(reads - observed, 20)
        self.assertEqual(versions, [p._version for p in self.sampler.parameters()])

    def test_decisions_are_checked_and_reused(self):
        torch, cache = self.torch, self.cache
        with self.assertRaises(ValueError):
            cache.decisions(None)
        for dtype in (torch.float32, torch.bfloat16, torch.float16, torch.float64):
            with self.subTest(dtype=dtype), torch.no_grad():
                schedule = cache.create(**dict(self.kw, dtype=dtype))
                flags = cache.decisions(schedule)
                self.assertIs(cache.decisions(schedule), flags)
                self.assertEqual(
                    flags,
                    tuple(bool(v > self.sampler.gamma_min) for v in schedule[1:]),
                )
                with self.assertRaises(ValueError):
                    cache.decisions(schedule.clone())
                with (
                    patch.object(self.sampler, "gamma_min", 1),
                    self.assertRaises(ValueError),
                ):
                    cache.decisions(schedule)
                staged = probe.with_flags(self.bench.stock, self.sampler, schedule)
                schedule.add_(1)
                with self.assertRaises(ValueError):
                    cache.decisions(schedule)
                with self.assertRaisesRegex(ValueError, "Stale"):
                    staged(noise_schedule=schedule)

    def test_single_entry_exact_configuration_and_threshold(self):
        torch = self.torch
        create = self.cache.create
        with torch.no_grad():
            initial = create(**self.kw)
            self.assertIs(create(**self.kw), initial)
            for name, value in (
                ("no_rollout_steps", 10),
                ("sigma_data", 16.0),
                ("s_max", 100.0),
                ("s_min", 0.001),
                ("p", 5),
                ("dtype", torch.bfloat16),
            ):
                with self.subTest(name=name):
                    kwargs = dict(self.kw, **{name: value})
                    other = create(**kwargs)
                    self.assertIsNot(other, initial)
                    self.assertIs(create(**kwargs), other)
                    self.assertTrue(
                        torch.equal(other, self.model.create_noise_schedule(**kwargs))
                    )
                    original = create(**self.kw)
                    self.assertIsNot(initial, original)
                    initial = original
            with patch.object(self.sampler, "gamma_min", 2.0):
                self.assertIsNot(create(**self.kw), initial)
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                amp = create(**self.kw)
            self.assertIsNot(create(**self.kw), amp)

    def test_stale_or_unrelated_inputs_use_stock(self):
        cache = self.cache
        with self.torch.no_grad(), patch.object(cache, "_original") as stock:
            schedule = cache.create(**self.kw)

            def check(value, start=0):
                result = cache.rollout(noise_schedule=value, start_step=start)
                self.assertIs(result, stock.return_value)
                stock.assert_called_once_with(noise_schedule=value, start_step=start)
                stock.reset_mock()

            check(schedule.clone())
            check(schedule, start=1)
            with patch.object(self.sampler, "gamma_min", 1.125):
                check(schedule)
            with self.torch.enable_grad():
                check(schedule)
            schedule[1:].add_(0.125)
            check(schedule)
            fresh = cache.create(**self.kw)
            self.assertIsNot(fresh, schedule)
            self.assertTrue(
                self.torch.equal(fresh, self.model.create_noise_schedule(**self.kw))
            )
            check(schedule)
            self.assertEqual(cache.counts, dict(rollout_fallbacks=6, builds=2))

    def test_unsupported_factory_calls(self):
        torch = self.torch
        create = self.cache.create
        with torch.no_grad():
            initial = create(**self.kw)
            with torch.enable_grad():
                self.assertIsNot(create(**self.kw), initial)
            with torch.inference_mode():
                self.assertTrue(create(**self.kw).is_inference())
            with patch.object(self.sampler, "training", False):
                self.assertIsNot(create(**self.kw), initial)
            self.assertIsNot(
                create(**dict(self.kw, sigma_data=torch.tensor(16))), initial
            )
            self.assertIsNot(create(**dict(self.kw, device="cpu")), initial)
            self.assertIsNot(
                create(
                    *(self.kw[k] for k in probe._SCALARS),
                    dtype=torch.float32,
                    device=self.kw["device"],
                ),
                initial,
            )
            with self.assertRaises(TypeError):
                create(**self.kw, unknown=3)
            with patch.object(self.cache, "_factory", return_value=initial[:3]):
                self.assertEqual(
                    create(**dict(self.kw, no_rollout_steps=5)).shape, (3,)
                )
            self.assertEqual(self.cache.counts, dict(factory_fallbacks=8, builds=1))

    def test_scope_is_reversible(self):
        factory = self.model.create_noise_schedule
        original = self.sampler._sample_rollout
        with (
            self.assertRaisesRegex(RuntimeError, "Expected installed"),
            self.cache.reference(),
        ):
            self.fail()
        with self.assertRaisesRegex(RuntimeError, "stop"), self.cache.install():
            with (
                self.assertRaisesRegex(RuntimeError, "already installed"),
                self.cache.install(),
            ):
                self.fail()
            with self.cache.reference():
                self.assertIs(self.model.create_noise_schedule, factory)
                self.assertEqual(self.sampler._sample_rollout, original)
                raise RuntimeError("stop")
        self.assertIs(self.model.create_noise_schedule, factory)
        self.assertEqual(self.sampler._sample_rollout, original)
        self.assertNotIn("_sample_rollout", vars(self.sampler))
        with (
            patch.object(probe, "SOURCE", "unrecognized"),
            self.assertRaisesRegex(ValueError, "Unexpected sampling source"),
        ):
            probe.ScheduleCache(self.sampler)
