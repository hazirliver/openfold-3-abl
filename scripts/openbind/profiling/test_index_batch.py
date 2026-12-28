"""Exact integer and fallback checks for the disposable batched index patch."""

import hashlib
import importlib.util
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import test_group_index as single


def candidate():
    here = Path(__file__).resolve().parent
    rel = Path("openfold3/core/utils/permutation_alignment.py")
    src = here.parents[2] / rel
    diff = here / "group-index-batch.patch"
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    if digest != "7f51dea4f3ce3aad9d4886783782f2e7986b58019325dda5e7d5f586e0639935":
        raise ValueError("Stock indexing file changed")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / rel
        path.parent.mkdir(parents=True)
        path.write_bytes(src.read_bytes())
        subprocess.run(["git", "apply", str(diff)], cwd=tmp, check=True)
        spec = importlib.util.spec_from_file_location("_test_index_batch", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


class BatchTest(single.GroupIndexTest):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.source = candidate()

    def test_768(self):
        for layout in ("sorted", "unsorted"):
            # These are ordinary tensor operations on CPU, with a known answer.
            # Any fall back to individual bounds checks here invalidates the probe.
            with patch.object(
                self.source,
                "check_out_of_bounds_indices",
                side_effect=AssertionError("per-group check"),
            ):
                trial = self.probe.run(self.source, 768, layout, False)
            self.assertEqual(trial["rows"], 8832)
            self.assertEqual(trial["multiple_choices"], 192)
            self.assertTrue(trial["inputs_unchanged"] and trial["rng_equal"])

    def test_ragged(self):
        import torch

        for layout in ("sorted", "unsorted"):
            for count in (16, 48, 96):
                batch, _ = self.probe.fixture(count, layout, "cpu")
                choices = batch["pred_ref_space_uid_to_perm"]
                for i, (key, table) in enumerate(choices.items()):
                    # Mixed int32/int64, repeated options and noncontiguous rows.
                    if len(table) > 1:
                        table = torch.cat((table, table[:1]), dim=0)
                    if i % 2:
                        table = table.long()
                    choices[key] = torch.stack([table, table], dim=-1)[..., 0]
                original = deepcopy(batch)
                state = self.probe.rng(False)
                expected = self.probe.stock.get_final_atom_permutation_index(**batch)
                with patch.object(
                    self.source,
                    "check_out_of_bounds_indices",
                    side_effect=AssertionError("unexpected fallback"),
                ):
                    out = self.source.get_final_atom_permutation_index(**batch)
                self.probe.exact(out, expected)
                self.probe.exact(original, batch)
                self.assertEqual(self.probe.rng(False), state)

    def test_invalid_identity_uses_original_checks(self):
        for layout in ("sorted", "unsorted"):
            batch, _ = self.probe.fixture(16, layout, "cpu")
            table = next(
                t for t in batch["pred_ref_space_uid_to_perm"].values() if len(t) == 1
            )
            table[0, 0] = table[0, 1]
            check = self.source.check_out_of_bounds_indices
            with (
                patch.object(
                    self.source, "check_out_of_bounds_indices", wraps=check
                ) as fallback,
                self.assertRaises(AssertionError),
            ):
                self.source.get_final_atom_permutation_index(**batch)
            self.assertGreater(fallback.call_count, 0)

    def test_empty_partial_invalid_or_unsupported(self):
        import torch

        check = self.source._checked_index_batch

        def ok(x):
            return check([12], {12: x}, [torch.arange(4)])

        self.assertTrue(ok(torch.arange(4).reshape(1, -1)))
        self.assertTrue(ok(torch.tensor([[3, 0], [0, 1]])))
        for table in (
            torch.tensor([[0, 1, 2]]),
            torch.tensor([[1, 0, 2, 3]]),
            torch.tensor([[0, 1, 2, 3], [0, 1, 2, 4]]),
            torch.tensor([[1, 2], [-1, 2]]),
            torch.empty((0, 4), dtype=torch.long),
            torch.ones(4),
            torch.ones((2, 4), dtype=torch.bool),
            torch.ones((2, 4)),
        ):
            self.assertFalse(ok(table))
        self.assertFalse(check([], {}, []))
        self.assertFalse(check([0], {}, [torch.arange(4)]))
        self.assertFalse(check([0], {0: torch.arange(4)}, []))
