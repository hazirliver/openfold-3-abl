"""One-shot CPU packing evidence through the real Lightning transfer."""

import importlib.util
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import sampler_transfer as probe
from scripts.openbind.profiling import test_sampler_gather as base


@unittest.skipUnless(
    all(importlib.util.find_spec(k) for k in ("torch", "numpy", "pytorch_lightning")),
    "Requires the training environment",
)
class Transfer(unittest.TestCase):
    fixture = base.SamplerGather.fixture

    @classmethod
    def setUpClass(cls):
        import torch

        from openfold3.core.data.framework.data_module import DataModule
        from openfold3.core.model.layers import sequence_local_atom_attention as atom

        cls.module = DataModule.__new__(DataModule)
        cls.torch, cls.atom = torch, atom

    def setUp(self):
        self.enterContext(self.torch.no_grad())
        self.cpu = self.torch.device("cpu")

    def move(self, *, valid=True):
        data, args = self.fixture(768)
        if not valid:
            data["atom_to_token_index"][0, 0, 1:] = self.torch.tensor([766, 0])
        raw = {k: v.squeeze(1) for k, v in data.items()}
        actual = self.module.transfer_batch_to_device(raw, self.cpu, 0)
        views = {k: v.unsqueeze(1) for k, v in actual.items()}
        for key in ("token_mask", "num_atoms_per_token"):
            args[key] = views[key]
        return views, args

    def test_verified_one_use_no_scalar_or_copy_at_sampler(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        torch = self.torch
        reads = []

        class Monitor(TorchDispatchMode):
            def __torch_dispatch__(self, op, types, args=(), kwargs=None):
                if op in (
                    torch.ops.aten._local_scalar_dense.default,
                    torch.ops.aten.repeat_interleave.Tensor,
                    torch.ops.aten.equal.default,
                ):
                    reads.append(str(op))
                return op(*args, **(kwargs or {}))

        call = self.atom.broadcast_token_feat_to_atoms
        for audit in (False, True):
            proof = probe.TransferEvidence(self.module, audit=audit)
            with proof.install():
                batch, args = self.move()
                expected = call(**args)
                with Monitor():
                    gather = probe.PreparedGather(proof, batch.copy())
                    with gather.install():
                        actual = self.atom.broadcast_token_feat_to_atoms(**args)
                self.assertEqual(gather.status, "verified")
                self.assertEqual(gather.counts, {"indexed": 1, "fallbacks": 0})
                self.assertEqual(reads, [])
                self.assertTrue(torch.equal(actual, expected))
                self.assertEqual(proof.take(batch), "unverified")
                self.assertIs(self.atom.broadcast_token_feat_to_atoms, call)
                self.move()  # Extra transfer before termination must not leak a proof.
            self.assertIsNone(proof.pending)
            self.assertEqual(self.module.transfer_batch_to_device, proof.original)

    def test_stale_mutated_or_reordered(self):
        proof = probe.TransferEvidence(self.module, audit=False)
        with proof.install():
            for k in probe._KEYS:
                live, args = self.move()
                live[k] = live[k].clone()
                self.assertEqual(proof.take(live), "stale")
                live, args = self.move()
                live[k].add_(0)
                self.assertEqual(proof.take(live), "stale")
            batch, args = self.move(valid=False)
            gather = probe.PreparedGather(proof, batch)
            self.assertEqual(gather.status, "unverified")
            with gather.install():
                self.atom.broadcast_token_feat_to_atoms(**args)
            self.assertEqual(gather.counts, {"indexed": 0, "fallbacks": 1})
            previous, _ = self.move()
            self.move()
            self.assertEqual(proof.take(previous), "stale")

    def test_feature_promotion_matches_stock_with_float_masks(self):
        torch = self.torch
        proof = probe.TransferEvidence(self.module, audit=False)
        with proof.install():
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                batch, args = self.move()
                args["token_feat"] = args["token_feat"].to(dtype)
                expected = self.atom.broadcast_token_feat_to_atoms(**args)
                with probe.PreparedGather(proof, batch).install() as gather:
                    actual = self.atom.broadcast_token_feat_to_atoms(**args)
                self.assertEqual(gather.counts["indexed"], 1)
                self.assertEqual(actual.dtype, expected.dtype)
                self.assertEqual(actual.stride(), expected.stride())
                self.assertTrue(
                    torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
                )

    def test_gradient_wrong_reference_and_late_mutation(self):
        proof = probe.TransferEvidence(self.module, audit=True)
        with proof.install():
            batch, args = self.move()
            gather = probe.PreparedGather(proof, batch)
            with gather.install():
                with self.torch.enable_grad():
                    self.atom.broadcast_token_feat_to_atoms(**args)
                self.atom.broadcast_token_feat_to_atoms(
                    **dict(args, token_mask=batch["token_mask"].clone())
                )
                batch["atom_mask"].zero_()
                self.atom.broadcast_token_feat_to_atoms(**args)
            self.assertEqual(gather.counts, {"indexed": 0, "fallbacks": 3})

    def test_provenance_and_exception_cleanup(self):
        with (
            patch.object(self.module, "transfer_batch_to_device", lambda *a: None),
            self.assertRaisesRegex(ValueError, "original"),
        ):
            probe.TransferEvidence(self.module, audit=True)
        proof = probe.TransferEvidence(self.module, audit=True)
        original = proof.original

        def corrupt(*args):
            result = original(*args).copy()
            result["atom_to_token_index"] = result["atom_to_token_index"].flip(-1)
            return result

        with (
            self.assertRaisesRegex(ValueError, "packing data changed"),
            proof.install(),
            patch.object(proof, "original", corrupt),
        ):
            self.move()
        self.assertIsNone(proof.pending)
        self.assertEqual(self.module.transfer_batch_to_device, original)
