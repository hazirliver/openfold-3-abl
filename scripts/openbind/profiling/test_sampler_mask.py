"""CPU checks for the scoped sampler mask observer."""

import importlib.util
import unittest
from collections import Counter
from unittest.mock import patch

from scripts.openbind.profiling import sampler_mask


@unittest.skipUnless(
    all(importlib.util.find_spec(pkg) for pkg in ("torch", "biotite", "gemmi")),
    "Requires the training environment",
)
class SamplerMask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from openfold3.core.utils import relpos

        cls.torch, cls.relpos = torch, relpos

    def setUp(self):
        pos = self.torch.arange(12).unsqueeze(0)
        ids = self.torch.ones_like(pos)
        self.batch = dict(
            residue_index=pos,
            token_index=pos,
            asym_id=ids,
            entity_id=ids,
            sym_id=ids,
            cyclic_mask=self.torch.zeros_like(pos, dtype=self.torch.bool),
        )
        self.capture = sampler_mask.MaskEvidence()

    def embed(self, batch):
        return self.relpos.relpos_complex(batch, 4, 2)

    def expand(self):
        return {key: value.unsqueeze(1) for key, value in self.batch.items()}

    def observe(self):
        stock = self.relpos.apply_cyclic_offsets
        with self.capture.observe():
            self.embed(self.batch)
        self.assertIs(self.relpos.apply_cyclic_offsets, stock)
        return self.expand()

    def fallback(self, batch, status="unverified"):
        result, reason = self.capture.prepare(batch)
        self.assertIs(result, batch)
        self.assertEqual(reason, status)

    def test_reuse_only_for_sampling_without_extra_reads(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        counts = Counter()

        class Count(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                counts[str(func)] += 1
                return func(*args, **(kwargs or {}))

        with Count():
            self.embed(self.batch)
            self.expand()
        stock = counts.copy()
        counts.clear()
        with Count():
            sampler = self.observe()
            view, reason = self.capture.prepare(sampler)
        self.assertEqual(stock["aten.any.default"], 1)
        self.assertGreaterEqual(stock["aten._local_scalar_dense.default"], 1)
        for op in (
            "aten.any.default",
            "aten._local_scalar_dense.default",
            "aten._to_copy.default",
        ):
            self.assertEqual(counts[op], stock[op])
        self.assertEqual(reason, "omitted")
        self.assertNotIn("cyclic_mask", view)
        self.assertIn("cyclic_mask", sampler)
        for key, value in view.items():
            self.assertIs(value, sampler[key])
        counts.clear()
        with Count():
            stock_output = self.embed(sampler)
        stock = counts.copy()
        counts.clear()
        with Count():
            staged_output = self.embed(view)
        self.assertTrue(self.torch.equal(staged_output, stock_output))
        for op in ("aten.any.default", "aten._local_scalar_dense.default"):
            self.assertEqual(counts[op], stock[op] - 1)
        self.fallback(sampler)

    def test_nonempty_and_missing(self):
        self.batch["cyclic_mask"][0, 3:8] = True
        self.fallback(self.observe(), "nonempty")
        del self.batch["cyclic_mask"]
        self.fallback(self.observe(), "missing")

    def test_version_storage_and_view_changes(self):
        original = self.batch["cyclic_mask"]
        for change in (
            lambda mask: mask.clone(),
            lambda mask: mask.detach(),
            lambda mask: original.detach().unsqueeze(1),
            lambda mask: mask.as_strided(mask.shape, (12, 0, 1)),
            lambda mask: mask.squeeze(1),
            lambda mask: mask[..., 1:],
            lambda mask: mask.zero_(),
        ):
            sampler = self.observe()
            sampler["cyclic_mask"] = change(sampler["cyclic_mask"])
            self.fallback(sampler)
        sampler = self.observe()
        original.data = original.clone()
        self.fallback(sampler)
        sampler = self.observe()
        original.fill_(True)
        self.fallback(sampler)

    def test_unsupported_masks(self):
        mask = self.batch["cyclic_mask"]
        with self.torch.inference_mode():
            inference = mask.clone()
        for invalid in (
            inference,
            mask.float(),
            mask[0],
            mask.unsqueeze(1),
            mask[:, :0],
        ):
            pos = self.torch.zeros_like(invalid, dtype=self.torch.int64)
            with self.capture.observe():
                self.relpos.apply_cyclic_offsets(
                    pos[..., None] - pos[..., None, :], pos, invalid, pos
                )
            self.fallback(dict(cyclic_mask=invalid.unsqueeze(1)))

    def test_ambiguous_unpinned_and_interrupted(self):
        with self.capture.observe():
            self.embed(self.batch)
            self.embed(self.batch)
        self.fallback(self.expand())
        with patch.object(sampler_mask, "SOURCE", "changed"):
            self.fallback(self.observe())
        stock = self.relpos.apply_cyclic_offsets
        with (
            self.assertRaisesRegex(RuntimeError, "interrupted"),
            self.capture.observe(),
        ):
            self.embed(self.batch)
            raise RuntimeError("interrupted")
        self.assertIs(self.relpos.apply_cyclic_offsets, stock)
        self.fallback(self.expand())


if __name__ == "__main__":
    unittest.main()
