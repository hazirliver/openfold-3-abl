"""Exercise the real parent rollout, including its schedule and AMP scopes."""

from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling.sampler_probe import Draw, exact, versions
from scripts.openbind.profiling.sampler_schedule import ScheduleCache
from scripts.openbind.profiling.test_sampler_staging import SamplerFixture


def parent(fixture, aux):
    """Keep OpenFold3._rollout and its helpers without allocating the trunk."""
    from openfold3.core.utils.relpos import relpos_complex
    from openfold3.projects.of3_all_atom.model import OpenFold3

    class Embed(fixture.torch.nn.Module):
        def forward(self, batch, **kwargs):
            return relpos_complex(batch, 4, 2)

    model = OpenFold3.__new__(OpenFold3)
    fixture.torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        architecture=fixture.config, settings=fixture.bench.model_config.settings
    )
    model.settings = model.config.settings
    model.shared = model.config.architecture.shared
    model.synced_generator = fixture.np.random.default_rng(model.shared.sync_seed)
    model.input_embedder = Embed()
    model.sample_diffusion = fixture.model
    model.diffusion_module = fixture.model.diffusion_module
    model.aux_heads = aux
    return model.train()


def inputs(fixture, tokens=12):
    """FP32 trunk outputs and batch features with the singleton sample axis."""
    from scripts.openbind.profiling import check_rollout_bias

    data = check_rollout_bias.inputs(fixture.config, tokens)
    return {k: data[k] for k in ("batch", "si_input", "si_trunk", "zij_trunk")}


class ParentRollout(SamplerFixture):
    def test_cold_reference_and_warm_parent(self):
        torch = self.torch
        data = inputs(self)
        schedules = []
        confidence = []

        def before(sampler, args, kwargs):
            self.assertFalse(torch.is_grad_enabled())
            # PyTorch 2.10 disables CPU AMP on entry to an FP32 scope.
            # CUDA can leave AMP enabled with FP32 selected.
            self.assertFalse(torch.is_autocast_enabled("cpu"))
            self.assertEqual(torch.get_autocast_dtype("cpu"), torch.float32)
            schedule = kwargs["noise_schedule"]
            self.assertEqual(schedule.shape, (21,))
            self.assertEqual(schedule.dtype, torch.float32)
            self.assertEqual(schedule.device, data["si_input"].device)
            self.assertEqual(kwargs["no_rollout_samples"], 1)
            self.assertTrue(kwargs["use_high_precision_attention"])
            schedules.append(schedule)

        def aux(*, batch, output, use_zij_trunk_embedding, **kwargs):
            self.assertIs(batch, data["batch"])
            self.assertIs(output["zij_trunk"], data["zij_trunk"])
            self.assertFalse(output["atom_positions_predicted"].requires_grad)
            self.assertTrue(torch.is_grad_enabled())
            self.assertEqual(torch.get_autocast_dtype("cpu"), torch.float32)
            confidence.append(use_zij_trunk_embedding)
            return {"aux": output["zij_trunk"].sum()}

        model = parent(self, aux)
        cache = ScheduleCache(model.sample_diffusion)
        state = versions(model, data)
        start = Draw(model, data["si_input"].device)

        def run():
            start.restore(model)
            with torch.enable_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
                result = model._rollout(**data)
                self.assertTrue(torch.is_grad_enabled())
                self.assertTrue(torch.is_autocast_enabled("cpu"))
                self.assertEqual(torch.get_autocast_dtype("cpu"), torch.bfloat16)
            self.assertTrue(result["aux"].requires_grad)
            self.assertEqual(versions(model, data), state)
            return result["atom_positions_predicted"]

        with (
            self.model.register_forward_pre_hook(before, with_kwargs=True),
            patch.object(
                model, "clear_autocast_cache", wraps=model.clear_autocast_cache
            ) as clear,
            cache.install(),
        ):
            cold = run()
            end = Draw(model, data["si_input"].device)
            with cache.reference():
                stock = run()
                end.check(model)
            warm = run()
            end.check(model)
        self.assertEqual(clear.call_count, 3)
        self.assertEqual(confidence, [True, True, True])
        self.assertEqual(cache.counts, dict(builds=1, hits=1, staged=2))
        self.assertIs(schedules[0], schedules[2])
        self.assertIsNot(schedules[0], schedules[1])
        self.assertTrue(exact(schedules[0], schedules[1]))
        self.assertEqual(len(cache.decisions(schedules[2])), 20)
        self.assertTrue(torch.isfinite(stock).all())
        self.assertGreater(stock.norm().item(), 0)
        self.assertTrue(exact(cold, stock))
        self.assertTrue(exact(warm, stock))

    def test_restores_parent_after_head_error(self):
        from openfold3.projects.of3_all_atom import model as owner

        torch = self.torch
        factory = owner.create_noise_schedule
        rollout = self.model._sample_rollout

        def aux(**kwargs):
            self.assertTrue(torch.is_grad_enabled())
            raise RuntimeError("head error")

        model = parent(self, aux)
        cache = ScheduleCache(model.sample_diffusion)
        data = inputs(self)
        with torch.enable_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            with self.assertRaisesRegex(RuntimeError, "head error"), cache.install():
                model._rollout(**data)
            self.assertTrue(torch.is_grad_enabled())
            self.assertTrue(torch.is_autocast_enabled("cpu"))
            self.assertEqual(torch.get_autocast_dtype("cpu"), torch.bfloat16)
        self.assertEqual(cache.counts, dict(builds=1, staged=1))
        self.assertIs(owner.create_noise_schedule, factory)
        self.assertEqual(self.model._sample_rollout, rollout)
