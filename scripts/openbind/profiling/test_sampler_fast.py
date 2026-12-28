"""Run the transfer, embedding check and actual parent mini-rollout together."""

from collections import Counter
from unittest.mock import patch

from scripts.openbind.profiling import sampler_fast as fast
from scripts.openbind.profiling.sampler_gather import _KEYS
from scripts.openbind.profiling.sampler_probe import Draw, exact, versions
from scripts.openbind.profiling.test_sampler_parent import inputs, parent
from scripts.openbind.profiling.test_sampler_staging import SamplerFixture


class FastRollout(SamplerFixture):
    def setUp(self):
        from openfold3.core.data.framework.data_module import DataModule

        self.dm = DataModule.__new__(DataModule)
        self.confidence = []

        def aux(*, batch, output, use_zij_trunk_embedding, **kwargs):
            self.assertIs(batch, self.active)
            self.assertIs(batch["cyclic_mask"], self.mask)
            self.assertTrue(self.torch.is_grad_enabled())
            self.confidence.append(use_zij_trunk_embedding)
            return dict(aux=output["zij_trunk"].sum())

        self.parent = parent(self, aux)
        self.cpu = self.torch.device("cpu")

    def run_parent(self, original, *, replace=None):
        torch = self.torch
        data = original.copy()
        data["batch"] = self.active = batch = data["batch"].copy()
        fields = (
            *_KEYS,
            "cyclic_mask",
            "residue_index",
            "token_index",
            "asym_id",
            "entity_id",
            "sym_id",
        )
        raw = {key: batch[key].squeeze(1) for key in fields}
        moved = self.dm.transfer_batch_to_device(raw, self.cpu, 0)
        seen = Counter()

        class Reads(self.bench.TorchDispatchMode):
            def __torch_dispatch__(self, op, types, args=(), kwargs=None):
                if op == torch.ops.aten._local_scalar_dense.default:
                    seen[str(args[0].dtype)] += 1
                if op == torch.ops.aten.repeat_interleave.Tensor:
                    seen["repeat"] += 1
                return op(*args, **(kwargs or {}))

        with torch.enable_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            self.parent.input_embedder(batch=moved)
            batch.update({key: t.unsqueeze(1) for key, t in moved.items()})
            if replace:
                batch[replace] = batch[replace].clone()
            self.mask = batch["cyclic_mask"]
            before = versions(self.parent, data)
            with Reads():
                out = self.parent._rollout(**data)
            self.assertEqual(versions(self.parent, data), before)
            self.assertTrue(torch.is_autocast_enabled("cpu"))
            self.assertTrue(out["aux"].requires_grad)
            self.assertFalse(out["atom_positions_predicted"].requires_grad)
        return out["atom_positions_predicted"], seen

    def test_reference_cold_and_warm_unequal_shapes(self):
        for reuse in (False, True):
            candidate = fast.Candidate(self.parent, self.dm, reuse=reuse)
            for i, n in enumerate((12, 18)):
                data = inputs(self, tokens=n)
                before = Draw(self.parent, self.cpu)
                stock, reads = self.run_parent(data)
                end = Draw(self.parent, self.cpu)
                before.restore(self.parent)
                with candidate.install():
                    trial, staged = self.run_parent(data)
                end.check(self.parent)
                self.assertEqual(self.confidence[-1], self.confidence[-2])
                self.assertTrue(exact(stock, trial))
                self.assertEqual((reads["torch.bool"], reads["repeat"]), (21, 20))
                self.assertEqual(staged["torch.bool"], 0)
                self.assertEqual(staged["torch.int32"], 0)
                self.assertEqual(staged["repeat"], 0)
                row = candidate.rows[i]
                self.assertEqual(row["mask"], "omitted")
                self.assertEqual(row["transfer"], "verified")
                self.assertEqual(
                    row["schedule"], {"staged": 1, "hits" if i else "builds": 1}
                )
                self.assertEqual(
                    row["gather"], {"indexed": 1 if reuse else 20, "fallbacks": 0}
                )
                self.assertEqual(row["atom_hits"], 19 if reuse else 0)
                self.assertEqual(row["encoder_hits"], 19 if reuse else 0)
                self.assertEqual(row["decoder_hits"], 19 if reuse else 0)
                self.assertEqual(row["payload_bytes"] > 0, reuse)

    def test_stale_mask_or_gather_only_disables_the_affected_path(self):
        candidate = fast.Candidate(self.parent, self.dm, reuse=True)
        with candidate.install():
            for key in ("cyclic_mask", "atom_to_token_index"):
                _, reads = self.run_parent(inputs(self), replace=key)
                row = candidate.rows[-1]
                if key == "cyclic_mask":
                    self.assertEqual(row["mask"], "unverified")
                    self.assertEqual(row["atom_hits"], 19)
                    self.assertEqual(reads["torch.bool"], 1)
                else:
                    self.assertEqual(row["transfer"], "stale")
                    self.assertEqual(row["mask"], "omitted")
                    self.assertEqual(row["gather"]["fallbacks"], 20)
                    self.assertEqual(row["atom_hits"], 0)
                    self.assertEqual(reads["repeat"], 20)

    def test_head_failure_cleans_up_hooks_and_proof(self):
        candidate = fast.Candidate(self.parent, self.dm, reuse=True)
        stock = self.parent.sample_diffusion.forward
        with (
            self.assertRaisesRegex(RuntimeError, "head"),
            candidate.install(),
            patch.object(self.parent, "aux_heads", side_effect=RuntimeError("head")),
        ):
            self.run_parent(inputs(self))
        self.assertEqual(self.parent.sample_diffusion.forward, stock)
        self.assertIsNone(candidate.transfer.pending)
        self.assertIsNone(candidate._pending)
        self.assertEqual(candidate.rows, [])
        self.assertNotIn("_sample_rollout", self.model.__dict__)

    def test_trunk_failure_before_sampler(self):
        candidate = fast.Candidate(self.parent, self.dm, reuse=True)
        data = inputs(self)
        raw = {
            k: v.squeeze(1)
            for k, v in data["batch"].items()
            if k
            in (
                *_KEYS,
                "cyclic_mask",
                "residue_index",
                "token_index",
                "asym_id",
                "entity_id",
                "sym_id",
            )
        }
        with self.assertRaisesRegex(RuntimeError, "trunk"), candidate.install():
            self.parent.input_embedder(
                batch=self.dm.transfer_batch_to_device(raw, self.cpu, 0)
            )
            self.assertIsNotNone(candidate.mask._proof)
            raise RuntimeError("trunk failed")
        self.assertIsNone(candidate.mask._proof)
        self.assertIsNone(candidate.transfer.pending)
