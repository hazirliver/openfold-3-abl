"""Original delivery, replay and rollback tests for the sampler-only shadow."""

import random
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import sampler_probe as probe
from scripts.openbind.profiling.test_sampler_staging import SamplerFixture


class SamplerProbeTest(SamplerFixture):
    def setUp(self):
        from openfold3.core.data.framework.data_module import DataModule
        from openfold3.core.utils import relpos

        self.parent = SimpleNamespace(
            input_embedder=SimpleNamespace(
                forward=lambda batch: relpos.relpos_complex(batch, 4, 2)
            ),
            config=SimpleNamespace(architecture=self.config),
            sample_diffusion=self.model,
            synced_generator=self.np.random.default_rng(973),
        )
        self.device = self.torch.device("cpu")
        self.datamodule = DataModule.__new__(DataModule)

    def install(self):
        shadow = probe.SamplerProbe(self.parent, self.datamodule)
        self.addCleanup(shadow.remove)
        return shadow

    def inputs(self, n=12):
        data = self.bench.sample(self.config, n, "cpu", steps=20)
        batch = data["batch"]
        # Reproduce the transition from input embedding to a singleton sample.
        batch["cyclic_mask"] = self.torch.zeros(1, n, dtype=self.torch.bool).unsqueeze(
            1
        )
        return data

    def embed(self, data):
        keys = ("token_mask", "num_atoms_per_token", "atom_mask", "atom_to_token_index")
        moved = self.datamodule.transfer_batch_to_device(
            {k: data["batch"][k].squeeze(1) for k in keys}, self.device, 0
        )
        data["batch"].update({k: t.unsqueeze(1) for k, t in moved.items()})
        self.parent.input_embedder.forward(
            {
                k: v.squeeze(1)
                for k, v in data["batch"].items()
                if k
                in (
                    "residue_index",
                    "token_index",
                    "asym_id",
                    "entity_id",
                    "sym_id",
                    "cyclic_mask",
                )
            }
        )

    def test_original_delivery_schedule_hit_and_teardown(self):
        before = self.parent.input_embedder.forward
        hooks = (len(self.model._forward_hooks), len(self.model._forward_pre_hooks))
        original = self.model.forward
        captures = []

        def deliver(**data):
            result = original(**data)
            captures.append(result)
            return result

        with self.torch.no_grad(), patch.object(self.model, "forward", deliver):
            shadow = self.install()
            for i, n in enumerate((12, 18)):
                data = self.inputs(n)
                shadow.advance(201 + i, 0, None)
                self.embed(data)
                captures.clear()
                start = probe.Draw(self.parent, self.device)
                stock = original(**data)
                end = probe.Draw(self.parent, self.device)
                start.restore(self.parent)
                live = self.model(**data)
                end.check(self.parent)
                self.assertEqual(len(captures), 3)
                self.assertIs(live, captures[0])
                self.assertTrue(probe.exact(stock, live))
                row = shadow.rows[i]
                self.assertEqual(row["mask"], "omitted")
                self.assertEqual(row["transfer"], "verified")
                self.assertEqual(
                    row["schedule"], {"staged": 1, "hits" if i else "builds": 1}
                )
                self.assertEqual(row["gather"], {"checked": 20, "fallbacks": 0})
                self.assertEqual(row["reuse"]["atom_checks"], 57)
                self.assertEqual(row["reuse"]["norm_checks"], 38)
                # Exercise the receipt schema and storage formula at both
                # synthetic atom lengths. Real receipts must be CUDA at 768.
                model = dict(row, crop=768, cuda=True, step=201)
                probe.validate(
                    [
                        dict(
                            model,
                            step=step,
                            schedule={
                                "staged": 1,
                                "builds" if step == 201 else "hits": 1,
                            },
                        )
                        for step in range(201, 206)
                    ],
                    0,
                )
                for key in ("stock", "candidate"):
                    self.assertEqual(row[key], {"exact": True, "relative": 0.0})
            shadow.remove()
        self.assertIs(before, self.parent.input_embedder.forward)
        self.assertEqual(
            hooks, (len(self.model._forward_hooks), len(self.model._forward_pre_hooks))
        )
        self.assertEqual(self.model.forward, original)

    def test_restore_all_rng_on_failed_replay(self):
        data = self.inputs()
        with self.torch.no_grad():
            start = probe.Draw(self.parent, self.device)
            self.model(**data)
            end = probe.Draw(self.parent, self.device)
            start.restore(self.parent)
            shadow = self.install()
            shadow.advance(201, 1, None)
            self.embed(data)

            def fail(**kwargs):
                random.random()
                self.parent.synced_generator.random()
                self.np.random.randn()
                self.torch.randn(2)
                raise RuntimeError("Replay interrupted")

            with (
                patch.object(shadow.cache, "rollout", fail),
                self.assertRaisesRegex(RuntimeError, "interrupted"),
            ):
                self.model(**data)
            end.check(self.parent)
            self.assertFalse(shadow.rows)
            self.assertIsNone(shadow.pending)
            self.assertIsNone(shadow.current)
            self.assertNotIn("_sample_rollout", self.model.__dict__)

    def test_last_schedule_write_aborts(self):
        data = self.inputs()
        with self.torch.no_grad():
            shadow = self.install()
            shadow.advance(201, 0, None)
            rollout = shadow.cache.rollout

            def mutate(**kwargs):
                result = rollout(**kwargs)
                kwargs["noise_schedule"].add_(0.25)
                return result

            with (
                patch.object(shadow.cache, "rollout", mutate),
                self.assertRaises(ValueError),
            ):
                self.model(**data)
            self.assertFalse(shadow.rows)

    def test_wrong_rng_or_delivery_aborts(self):
        data = self.inputs()
        with self.torch.no_grad():
            shadow = self.install()
            shadow.advance(201, 0, None)
            original = shadow.stock

            def changed(**kwargs):
                self.torch.randn(2)
                return original(**kwargs)

            with (
                patch.object(shadow, "stock", changed),
                self.assertRaisesRegex(ValueError, "RNG"),
            ):
                self.model(**data)
            self.assertFalse(shadow.rows)
            with self.assertRaisesRegex(ValueError, "bound"):
                probe.compare(self.torch.ones(3), self.torch.zeros(3))
            with self.assertRaisesRegex(ValueError, "boundary"):
                shadow.advance(202, 0, None)
