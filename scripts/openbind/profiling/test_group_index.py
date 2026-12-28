"""CPU checks for the isolated group-index candidate and timing protocol."""

import importlib.util
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("biotite"),
    "Requires the OpenFold3 environment",
)
class GroupIndexTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from scripts.openbind.profiling import check_group_index

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.probe = check_group_index
        cls.source = check_group_index.candidate()

    def test_full_size_cpu(self):
        state = self.probe.rng(False)
        for layout, expected in (("sorted", 0), ("unsorted", 2)):
            result = self.probe.run(self.source, 384, layout, False)
            self.assertEqual(result["rows"], 4416)
            self.assertEqual(result["multiple_choices"], 96)
            self.assertEqual(result["dispatch"], dict(helper=2, fallback=expected))
            self.assertTrue(result["simulated"])
            self.assertNotIn("samples", result)
        self.assertEqual(self.probe.rng(False), state)
        self.assertFalse(hasattr(self.probe.stock, "_split_ordered_groups"))

    def test_split_order_and_repeated_ids(self):
        import torch

        for keys, dtype, fallback in (
            ([0, 0, 0, 5, 7, 7], torch.int32, False),
            ([-1, -1, 4, 6, 6], torch.int64, False),
            ([1, 1, 1], torch.int64, False),
            ([3, 1, 3, 2, 1], torch.int64, True),
            ([3, 3, 1, 1], torch.int32, True),
            ([1, 1, 2], torch.int16, True),
            ([], torch.int32, True),
        ):
            ids = torch.tensor(keys, dtype=dtype)
            values = torch.arange(3 * len(keys)).view(3, len(keys)).t()
            for features in (values, [values, values[:, 0].float()]):
                with (
                    self.subTest(keys=keys, dtype=dtype),
                    patch.object(
                        self.source,
                        "split_feats_by_id",
                        wraps=self.source.split_feats_by_id,
                    ) as original,
                ):
                    expected = self.probe.stock.split_feats_by_id(features, ids)
                    actual = self.source._split_ordered_groups(features, ids)
                    self.assertEqual(original.call_count, int(fallback))
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_ties_choose_the_first_row(self):
        import torch

        batch, _ = self.probe.fixture(8, "sorted", "cpu")
        batch["gt_positions"].zero_()
        batch["pred_positions_aligned"].zero_()
        choices = batch["pred_ref_space_uid_to_perm"]
        first = next(iter(choices))
        choices[first] = choices[first].flip(0)
        width = choices[first].shape[1]
        expected = torch.arange(len(batch["gt_positions"]))
        expected[:width] = expected[:width].flip(0)
        for source in (self.probe.stock, self.source):
            actual = source.get_final_atom_permutation_index(**batch)
            self.probe.exact(actual, expected)

    def test_invalid_single_and_multiple_choice_indices(self):
        for multiple in (False, True):
            for negative in (False, True):
                batch, _ = self.probe.fixture(8, "sorted", "cpu")
                choices = batch["pred_ref_space_uid_to_perm"]
                item = next(x for x in choices.values() if (len(x) > 1) == multiple)
                item[-1, 0] = -1 if negative else item.shape[1]
                for source in (self.probe.stock, self.source):
                    with self.assertRaises(AssertionError):
                        source.get_final_atom_permutation_index(**batch)

    def test_guard_failures(self):
        import torch

        original = self.source.get_final_atom_permutation_index

        def corrupt(**batch):
            result = original(**batch)
            if field == "input":
                batch["gt_positions"].add_(1)
            elif field == "rng":
                torch.rand(1)
            else:
                result[0] = -1
            return result

        for field in ("input", "rng", "output"):
            with (
                self.subTest(field=field),
                torch.random.fork_rng(devices=[]),
                patch.object(self.source, "get_final_atom_permutation_index", corrupt),
                self.assertRaises(AssertionError),
            ):
                self.probe.run(self.source, 8, "sorted", False)

    def test_alternating_synchronized_pairs(self):
        batch, expected = self.probe.fixture(8, "sorted", "cpu")
        functions = dict(
            stock=self.probe.stock.get_final_atom_permutation_index,
            candidate=self.source.get_final_atom_permutation_index,
        )
        # Mock only the clock and the CUDA barriers. Run both CPU index functions.
        ticks = []
        for i in range(10):
            times = (9, 9) if i < 2 else (2, 4) if i % 2 else (4, 2)
            for ms in times:
                ticks.extend((0, ms / 1000))
        sync = Mock()
        with patch.object(self.probe, "perf_counter", side_effect=ticks):
            data = self.probe.measure(functions, batch, expected, sync)
        self.assertEqual(sync.call_count, 40)
        self.assertEqual(len(data["samples"]), 10)
        for i, row in enumerate(data["samples"]):
            self.assertEqual(
                row["order"], ["stock", "candidate"][:: (-1 if i % 2 else 1)]
            )
            self.assertEqual(row["warmup"], i < 2)
        self.assertEqual(data["median_wall_ms"], dict(stock=4, candidate=2))
        self.assertEqual(data["median_paired_speedup"], 2)
        self.assertEqual(data["median_saved_ms"], 2)


if __name__ == "__main__":
    unittest.main()
