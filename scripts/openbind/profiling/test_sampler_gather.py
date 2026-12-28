"""CPU checks for the diagnostic sampler gather."""

import importlib.util
import unittest
from unittest.mock import patch

from scripts.openbind.profiling.sampler_gather import GatherAudit


@unittest.skipUnless(
    all(importlib.util.find_spec(k) for k in ("torch", "numpy", "ml_collections")),
    "Requires the training environment",
)
class SamplerGather(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from openfold3.core.model.layers import sequence_local_atom_attention as atom

        cls.torch, cls.atom = torch, atom
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def setUp(self):
        self.enterContext(self.torch.no_grad())

    def fixture(self, width=4):
        torch = self.torch
        counts = torch.zeros(1, 1, width, dtype=torch.int32)
        counts[..., 0] = 2
        counts[..., 1] = 3  # Masked, with nonzero raw count.
        counts[..., -2] = 1
        mask = torch.ones(1, 1, width)
        mask[..., 1] = mask[..., -1] = 0
        batch = dict(
            token_mask=mask,
            num_atoms_per_token=counts,
            atom_mask=torch.ones(1, 1, 3),
            atom_to_token_index=torch.tensor([[[0, 0, width - 2]]], dtype=torch.int32),
        )
        return batch, dict(
            token_mask=mask,
            num_atoms_per_token=counts,
            token_feat=torch.arange(width * 5).float().reshape(1, 1, width, 5),
            token_dim=-2,
        )

    def test_shadow_calls_and_restore(self):
        torch, atom = self.torch, self.atom
        batch, args = self.fixture(768)
        stock = atom.broadcast_token_feat_to_atoms
        gather = atom.broadcast_token_feat_to_atoms_by_index
        audit = GatherAudit(batch)
        rng = torch.get_rng_state()
        with (
            patch.object(atom, "broadcast_token_feat_to_atoms", wraps=stock) as ref,
            patch.object(
                atom, "broadcast_token_feat_to_atoms_by_index", wraps=gather
            ) as new,
            audit.install(),
        ):
            for dtype in (torch.float32, torch.bfloat16):
                args["token_feat"] = args["token_feat"].to(dtype)
                result = atom.broadcast_token_feat_to_atoms(**args)
                expected = stock(**args)
                self.assertTrue(torch.equal(result, expected))
                self.assertEqual(result.stride(), expected.stride())
        self.assertEqual(ref.call_count, 2)
        self.assertEqual(new.call_count, 2)
        self.assertEqual(audit.counts, {"checked": 2, "fallbacks": 0})
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertIs(atom.broadcast_token_feat_to_atoms, stock)

    def decline(self, audit, args):
        atom, torch = self.atom, self.torch
        expected = atom.broadcast_token_feat_to_atoms(**args)
        with (
            patch.object(atom, "broadcast_token_feat_to_atoms_by_index") as gather,
            audit.install(),
        ):
            result = atom.broadcast_token_feat_to_atoms(**args)
        gather.assert_not_called()
        self.assertEqual(audit.counts, {"checked": 0, "fallbacks": 1})
        self.assertTrue(torch.equal(result, expected))
        self.assertEqual(result.requires_grad, expected.requires_grad)

    def test_bad_map_or_mask(self):
        torch = self.torch
        for key, value in (
            ("atom_to_token_index", [0, 2, 0]),  # Correct histogram, wrong order.
            ("atom_to_token_index", [-1, 0, 2]),  # Clamp would hide this error.
            ("atom_to_token_index", [0, 0, 4]),
            ("atom_to_token_index", [0.0, 0.0, 2.5]),
            ("atom_to_token_index", [0, 0]),
            ("atom_mask", [1.0, 0.0, 1.0]),
        ):
            with self.subTest(key=key, value=value):
                batch, args = self.fixture()
                batch[key] = torch.tensor([[value]])
                self.decline(GatherAudit(batch), args)
        batch, args = self.fixture()
        batch["atom_mask"] = torch.tensor([[[1.0, 1.0, 1.0, 0.0]]])
        batch["atom_to_token_index"] = torch.tensor([[[0, 0, 2, 0]]])
        self.decline(GatherAudit(batch), args)
        batch, args = self.fixture()
        del batch["atom_to_token_index"]
        self.decline(GatherAudit(batch), args)
        batch, args = self.fixture()
        batch["token_mask"][..., 0] = 1.25
        self.decline(GatherAudit(batch), args)

    def test_stale_or_unrelated_inputs(self):
        for key in self.fixture()[0]:
            for mode in ("version", "identity"):
                with self.subTest(key=key, mode=mode):
                    batch, args = self.fixture()
                    audit = GatherAudit(batch)
                    if mode == "version":
                        batch[key].add_(0)
                    else:
                        batch[key] = batch[key].clone()
                    self.decline(audit, args)
        for key in ("token_mask", "num_atoms_per_token"):
            batch, args = self.fixture()
            args[key] = args[key].clone()
            self.decline(GatherAudit(batch), args)

    def test_outside_single_sample_no_grad_path(self):
        batch, args = self.fixture()
        args["token_feat"] = args["token_feat"].repeat(1, 2, 1, 1)
        self.decline(GatherAudit(batch), args)
        batch, args = self.fixture()
        args["max_num_atoms_per_token"] = 4
        self.decline(GatherAudit(batch), args)
        batch, args = self.fixture()
        args["token_feat"].requires_grad_(True)
        with self.torch.enable_grad():
            self.decline(GatherAudit(batch), args)

    def test_detects_byte_stride_and_version_changes(self):
        atom = self.atom
        stock = atom.broadcast_token_feat_to_atoms
        gather = atom.broadcast_token_feat_to_atoms_by_index
        for change in ("zero", "stride", "version"):
            with self.subTest(change=change):
                batch, args = self.fixture()

                def corrupt(*values, change=change):
                    result = gather(*values)
                    if change == "zero":
                        result[..., 0, 0] = -0.0
                    elif change == "stride":
                        result = result.as_strided(
                            result.shape, (1, *result.stride()[1:])
                        )
                    else:
                        values[3].add_(0)
                    return result

                audit = GatherAudit(batch)
                with (
                    patch.object(
                        atom, "broadcast_token_feat_to_atoms_by_index", corrupt
                    ),
                    self.assertRaisesRegex(ValueError, "Gather"),
                    audit.install(),
                ):
                    atom.broadcast_token_feat_to_atoms(**args)
                self.assertEqual(audit.counts, {"checked": 0, "fallbacks": 0})
                self.assertIs(atom.broadcast_token_feat_to_atoms, stock)


if __name__ == "__main__":
    unittest.main()
