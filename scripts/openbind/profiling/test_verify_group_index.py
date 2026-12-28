"""Rank-local smoke and rejection tests using the actual group-index patch."""

import importlib.util
import os
import random
import tempfile
import unittest
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import verify_group_index as verify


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
            )
            for step in range(201, 206)
        ]
        self.assertEqual(verify.validate(rows, 3)["groups"], 60)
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

        from scripts.openbind.profiling import check_group_index

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.probe = check_group_index
        cls.candidate = check_group_index.candidate()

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
        state = self.probe.rng(False)
        for i in range(5):
            self.trainer.global_step = 200 + i
            layout = "unsorted" if i % 2 else "sorted"
            batch, expected = self.probe.fixture(8, layout, "cpu")
            # DispatchCounts patches only after installation and exits at 201.
            dispatch = patch.object(
                self.candidate, "_split_ordered_groups", wraps=helper
            )
            with dispatch if i == 0 else nullcontext() as counter:
                actual = self.candidate.get_final_atom_permutation_index(**batch)
                if i == 0:
                    self.assertEqual(counter.call_count, 2)
            self.assertIs(self.candidate._split_ordered_groups, helper)
            self.probe.exact(actual, expected)
            self.assertEqual(rows[-1]["fallbacks"], 2 if i % 2 else 0)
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
            ),
        )
        with self.assertRaises(verify.VerificationFailed):
            self.candidate.get_final_atom_permutation_index(**batch)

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
