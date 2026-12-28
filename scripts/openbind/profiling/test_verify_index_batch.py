"""Offline receipt and CPU live-hook tests for batched index decisions."""

import importlib.util
import os
import random
import tempfile
import unittest
from collections import OrderedDict
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import verify_index_batch as verify


class ReceiptTest(unittest.TestCase):
    def test_no_torch_needed(self):
        rows = [
            dict(
                rank=3,
                step=step,
                exact=1,
                rng_equal=1,
                calls=1,
                indices=100,
                helpers=4,
                reference_splits=4,
                groups=12,
                fallbacks=1,
                fallback_groups=2,
                batch_calls=1,
                batch_fallbacks=1,
                batch_tables=6,
                batch_groups=4,
            )
            for step in range(201, 206)
        ]
        self.assertEqual(verify.validate(rows, 3)["groups"], 60)
        rejected = [
            row | dict(batch_calls=0, batch_fallbacks=2, batch_groups=0) for row in rows
        ]
        self.assertEqual(verify.validate(rejected, 3)["batch_groups"], 0)
        for key in ("batch_calls", "batch_fallbacks", "batch_tables", "batch_groups"):
            missing = rows[0].copy()
            del missing[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify.validate([missing, *rows[1:]], 3)
        for incorrect in (rows[:-1], rows[::-1], rows + [rows[-1]]):
            with self.assertRaises(ValueError):
                verify.validate(incorrect, 3)
        for changes in (
            dict(rank=4),
            dict(step=205),
            dict(exact=True),
            dict(rng_equal=0),
            dict(calls=2),
            dict(indices=0),
            dict(helpers=0),
            dict(reference_splits=6),
            dict(helpers=3, reference_splits=3),
            dict(fallbacks=5),
            dict(fallbacks=0),
            dict(fallbacks=4),
            dict(fallback_groups=11),
            dict(groups=0),
            dict(batch_calls=True),
            dict(batch_fallbacks=0),
            dict(batch_calls=-1, batch_fallbacks=3),
            dict(batch_calls=3, batch_fallbacks=-1),
            dict(batch_tables=13),
            dict(batch_tables=3),
            dict(batch_groups=-1),
            dict(batch_groups=0),
            dict(batch_calls=0, batch_fallbacks=2),
            dict(batch_calls=2, batch_fallbacks=0),
            dict(batch_groups=0, batch_calls=0, batch_fallbacks=0),
            dict(extra=1),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                verify.validate([rows[0] | changes, *rows[1:]], 3)

    def test_hash_precedes_execution(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(os.environ, PAIR_ROOT=root),
        ):
            target = Path(root) / "baseline/src" / verify._SOURCE
            target.parent.mkdir(parents=True)
            target.write_text("raise AssertionError('must not execute')")
            with self.assertRaisesRegex(ValueError, "reference hash"):
                verify._reference()


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("biotite"),
    "Requires the OpenFold3 environment",
)
class InstalledTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from scripts.openbind.profiling import check_group_index, test_index_batch

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.probe = check_group_index
        cls.candidate = test_index_batch.candidate()

    def setUp(self):
        from openfold3.core import utils

        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, PAIR_ROOT=root))
        target = Path(root) / "baseline/src" / verify._SOURCE
        target.parent.mkdir(parents=True)
        target.symlink_to(Path(self.probe.stock.__file__).resolve())
        self.enterContext(patch.object(utils, "permutation_alignment", self.candidate))
        self.trainer = SimpleNamespace(global_step=200, global_rank=3)
        self.original = self.candidate.get_final_atom_permutation_index
        self.addCleanup(
            setattr, self.candidate, "get_final_atom_permutation_index", self.original
        )

    def test_dispatch_once_and_five_real_cpu_comparisons(self):
        from contextlib import nullcontext

        rows = verify.install(None, self.trainer)
        helper = self.candidate._split_ordered_groups
        decision = self.candidate._checked_index_batch
        state = self.probe.rng(False)
        for i in range(5):
            self.trainer.global_step = 200 + i
            layout = "unsorted" if i % 2 else "sorted"
            batch, expected = self.probe.fixture(8, layout, "cpu")
            # A dict subclass forces the real fallback independently of ID order.
            if i in (2, 3):
                key = "pred_ref_space_uid_to_perm"
                batch[key] = OrderedDict(batch[key])
            # DispatchCounts patches only after installation and exits at 201.
            dispatch = patch.object(
                self.candidate, "_split_ordered_groups", wraps=helper
            )
            with dispatch if i == 0 else nullcontext() as counter:
                actual = self.candidate.get_final_atom_permutation_index(**batch)
                if i == 0:
                    self.assertEqual(counter.call_count, 2)
            self.assertIs(self.candidate._split_ordered_groups, helper)
            self.assertIs(self.candidate._checked_index_batch, decision)
            self.probe.exact(actual, expected)
            self.assertEqual(rows[-1]["fallbacks"], 2 if i % 2 else 0)
            self.assertEqual(rows[-1]["batch_tables"], 8)
            self.assertEqual(rows[-1]["batch_groups"], 0 if i in (2, 3) else 8)
        self.assertEqual(self.probe.rng(False), state)
        self.assertEqual(
            verify.validate(rows, 3),
            dict(
                calls=5,
                indices=460,
                helpers=10,
                reference_splits=10,
                fallbacks=4,
                groups=80,
                fallback_groups=32,
                batch_calls=3,
                batch_fallbacks=2,
                batch_tables=40,
                batch_groups=24,
            ),
        )
        with self.assertRaises(verify.VerificationFailed):
            self.candidate.get_final_atom_permutation_index(**batch)

    def test_mixed_decisions_with_unequal_key_counts(self):
        import torch

        batch, expected = self.probe.fixture(8, "sorted", "cpu")
        for side in ("pred", "gt"):
            batch[side + "_mol_entity_id"][3:] = 2
        batch["optimal_mol_permutation"][(2, 1)] = (2, 1)
        # Keep values unchanged but make one table in molecule 2 a subclass.
        choices = batch["pred_ref_space_uid_to_perm"]
        last = max(choices)
        choices[last] = torch.nn.Parameter(choices[last], requires_grad=False)
        rows = verify.install(None, self.trainer)
        actual = self.candidate.get_final_atom_permutation_index(**batch)
        self.probe.exact(actual, expected)
        self.assertEqual(rows[0]["helpers"], 4)
        self.assertEqual(rows[0]["groups"], 16)
        self.assertEqual(rows[0]["batch_calls"], 1)
        self.assertEqual(rows[0]["batch_fallbacks"], 1)
        self.assertEqual(rows[0]["batch_tables"], 8)
        self.assertEqual(rows[0]["batch_groups"], 3)

    def test_full_384_prefix_with_partial_fallback(self):
        from copy import deepcopy

        import torch

        rows = verify.install(None, self.trainer)
        state = self.probe.rng(False)
        boundaries = (16, 72, 128, 248, 368)
        for step, cut in enumerate(boundaries, 201):
            self.trainer.global_step = step - 1
            layout = "sorted" if step % 2 else "unsorted"
            batch, expected = self.probe.fixture(384, layout, "cpu")
            for side in ("pred", "gt"):
                batch[side + "_mol_entity_id"][cut:] = 2
            batch["optimal_mol_permutation"][(2, 1)] = (2, 1)
            # One nonstandard table sends only the second molecule back to
            # per-group checks. The same integer answer must survive either path.
            tables = batch["pred_ref_space_uid_to_perm"]
            last = max(tables)
            tables[last] = torch.nn.Parameter(tables[last], requires_grad=False)
            original = deepcopy(batch)
            actual = self.candidate.get_final_atom_permutation_index(**batch)
            self.probe.exact(actual, expected)
            self.probe.exact(batch, original)
            self.assertEqual(rows[-1]["batch_groups"], cut)
        self.assertEqual(state, self.probe.rng(False))
        totals = verify.validate(rows, 3)
        self.assertEqual(totals["indices"], 5 * 4416)
        self.assertEqual(totals["batch_tables"], 5 * 384)
        self.assertEqual(totals["batch_groups"], sum(boundaries))
        self.assertEqual(totals["batch_fallbacks"], 5)

    def test_missing_non_boolean_and_bypassed_decision(self):
        batch, _ = self.probe.fixture(8, "sorted", "cpu")
        decision = self.candidate._checked_index_batch
        with (
            patch.object(self.candidate, "_checked_index_batch", None),
            self.assertRaises(ValueError),
        ):
            verify.install(None, self.trainer)
        with patch.object(self.candidate, "_checked_index_batch", return_value=1):
            rows = verify.install(None, self.trainer)
            with self.assertRaises(verify.VerificationFailed):
                self.candidate.get_final_atom_permutation_index(**batch)
            self.assertEqual(rows, [])

        @wraps(self.original)
        def bypass(*a, **kw):
            # Correct indices and split counts, but the decision is unobserved.
            with patch.object(self.candidate, "_checked_index_batch", decision):
                return self.original(*a, **kw)

        with patch.object(self.candidate, "get_final_atom_permutation_index", bypass):
            rows = verify.install(None, self.trainer)
            with self.assertRaises(verify.VerificationFailed):
                self.candidate.get_final_atom_permutation_index(**batch)
            self.assertEqual(rows, [])

    def test_failures_escape_outer_alignment_fallback(self):
        import numpy as np
        import torch

        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        batch, expected = self.probe.fixture(8, "sorted", "cpu")
        for variant in (
            "dtype",
            "value",
            "device",
            "missing",
            "error",
            "torch",
            "numpy",
            "python",
        ):

            @wraps(self.original)
            def changed(*args, variant=variant, **kwargs):
                if variant == "missing":
                    return expected
                result = self.original(*args, **kwargs)
                if variant == "value":
                    result[0] = -1
                if variant == "dtype":
                    return result.int()
                if variant == "device":
                    return result.to("meta")
                if variant == "error":
                    raise RuntimeError("candidate failure")
                if variant == "torch":
                    torch.rand(1)
                if variant == "numpy":
                    np.random.random()
                if variant == "python":
                    random.random()
                return result

            with (
                self.subTest(variant=variant),
                torch.random.fork_rng(devices=[]),
                patch.object(
                    self.candidate, "get_final_atom_permutation_index", changed
                ),
            ):
                rows = verify.install(None, self.trainer)
                with self.assertRaises(verify.VerificationFailed):
                    try:
                        self.candidate.get_final_atom_permutation_index(**batch)
                    except Exception:
                        self.fail("Alignment fallback swallowed the mismatch")
                self.assertEqual(rows, [])

    def test_missing_step_and_duplicate_installation(self):
        batch, _ = self.probe.fixture(8, "sorted", "cpu")
        rows = verify.install(None, self.trainer)
        with self.assertRaises(ValueError):
            verify.install(None, self.trainer)
        self.trainer.global_step = 201
        with self.assertRaises(verify.VerificationFailed):
            self.candidate.get_final_atom_permutation_index(**batch)
        self.assertEqual(rows, [])


if __name__ == "__main__":
    unittest.main()
