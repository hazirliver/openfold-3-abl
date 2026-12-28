"""Replay a full 20-step CPU sampler with and without atom conditioning reuse."""

from copy import deepcopy
from unittest.mock import patch

from scripts.openbind.profiling import sampler_atoms as probe
from scripts.openbind.profiling.sampler_gather import GatherAudit
from scripts.openbind.profiling.sampler_probe import exact
from scripts.openbind.profiling.test_sampler_staging import SamplerFixture


class AtomReplay(SamplerFixture):
    def test_fresh_coordinate_projection_and_exact_fixed_results(self):
        torch = self.torch
        encoder = self.model.diffusion_module.atom_attn_enc
        original = encoder.get_atom_reps
        for n in (12, 18):
            inputs = self.bench.sample(self.config, n, "cpu", steps=20)
            with torch.no_grad():
                state = torch.get_rng_state()
                stock = self.model(**inputs)
                end = torch.get_rng_state()
                for compare, norms in ((exact, False), (exact, True), (None, True)):
                    torch.set_rng_state(state)
                    reuse = probe.AtomReuse(self.model, compare=compare, norms=norms)
                    gather = GatherAudit(inputs["batch"])
                    with (
                        reuse.install(),
                        gather.install(),
                        patch.object(reuse, "stock", wraps=original) as full,
                        patch.object(
                            encoder.noisy_position_embedder.linear_r,
                            "forward",
                            wraps=encoder.noisy_position_embedder.linear_r.forward,
                        ) as projection,
                    ):
                        replay = self.model(**inputs)
                    self.assertEqual(reuse.hits, 19)
                    self.assertEqual(reuse.checks, 57 if compare else 0)
                    self.assertEqual(reuse.norm_checks, 38 if compare and norms else 0)
                    self.assertEqual(
                        reuse.norm_hits, {"encoder": 19, "decoder": 19} if norms else {}
                    )
                    self.assertEqual(reuse.norm_bytes > 0, norms)
                    self.assertFalse(reuse.normalized)
                    self.assertEqual(full.call_count, 20 if compare else 1)
                    self.assertEqual(gather.counts["checked"], full.call_count)
                    self.assertEqual(projection.call_count, 39 if compare else 20)
                    self.assertGreater(reuse.retained, 0)
                    self.assertIsNone(reuse._cl)
                    self.assertIsNone(reuse._plm)
                    self.assertTrue(exact(replay, stock))
                    self.assertTrue(torch.equal(torch.get_rng_state(), end))
                    self.assertEqual(encoder.get_atom_reps, original)
                    with self.assertRaisesRegex(ValueError, "across"), reuse.install():
                        self.fail("Reinstalled a completed cache")

    def test_corruption_and_last_decoder_write(self):
        torch = self.torch
        data = self.bench.sample(self.config, 12, "cpu", steps=2)
        encoder = self.model.diffusion_module.atom_attn_enc
        with torch.no_grad():
            for target in ("cache", "input", "comparison", "decoder"):
                probe_data = self.bench.sample(self.config, 12, "cpu", steps=2)
                check = (lambda *args: False) if target == "comparison" else exact
                reuse = probe.AtomReuse(self.model, compare=check, norms=True)
                with (
                    self.subTest(target=target),
                    self.assertRaisesRegex(ValueError, "Changed"),
                    reuse.install(),
                ):
                    self.model(**probe_data)
                    if target == "cache":
                        reuse._plm.add_(1)
                    if target == "decoder":
                        reuse.normalized["decoder"].zero_()
                    if target == "input":
                        probe_data["batch"]["ref_charge"].zero_()
                self.assertIsNone(reuse._fixed)
                self.assertNotIn("get_atom_reps", encoder.__dict__)
            self.assertTrue(torch.isfinite(self.model(**data)).all())

    def test_refuses_gradient_path(self):
        data = self.bench.sample(self.config, 12, "cpu", steps=2)
        reuse = probe.AtomReuse(self.model, compare=exact)
        with self.assertRaisesRegex(ValueError, "no-grad"), reuse.install():
            self.model(**data)

    def test_protect_fixed_weights_after_final_use(self):
        enc = self.model.diffusion_module.atom_attn_enc
        dec = self.model.diffusion_module.atom_attn_dec
        data = self.bench.sample(self.config, 12, "cpu", steps=2)
        for layer in (
            enc.ref_atom_feature_embedder,
            enc.noisy_position_embedder,
            enc.linear_l,
            enc.linear_m,
            enc.pair_mlp,
            enc.atom_transformer.layer_norm_z,
            dec.atom_transformer.layer_norm_z,
        ):
            reuse = probe.AtomReuse(self.model, compare=None, norms=True)
            with (
                self.subTest(layer=type(layer).__name__),
                self.torch.no_grad(),
                self.assertRaisesRegex(ValueError, "Changed sampler"),
                reuse.install(),
            ):
                self.model(**data)
                next(layer.parameters()).add_(0)

    def test_normalization_settings_and_module_identity(self):
        dec = self.model.diffusion_module.atom_attn_dec.atom_transformer
        data = self.bench.sample(self.config, 12, "cpu", steps=2)
        for change in (
            patch.object(dec.layer_norm_z, "eps", dec.layer_norm_z.eps * 2),
            patch.object(dec, "layer_norm_z", deepcopy(dec.layer_norm_z)),
        ):
            reuse = probe.AtomReuse(self.model, compare=None, norms=True)
            with self.torch.no_grad(), reuse.install():
                self.model(**data)
                with change, self.assertRaisesRegex(ValueError, "Changed sampler"):
                    reuse._guard()
