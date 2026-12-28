"""Verify the published slot estimates and reject modified source data."""

import subprocess
import sys
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import tpf_slot_cost as cost


class SlotCost(unittest.TestCase):
    def test_public_projection(self):
        output = subprocess.check_output(
            [sys.executable, "-BS", "-m", cost.__name__], text=True
        )
        self.assertEqual(output, cost.report() + "\n")
        self.assertIn("| 32 + 0 | 9.28 | 17.297 | 59.23 | — |", output)
        self.assertIn("| 48 + 0 | 13.92 | 12.656 | 88.84 | — |", output)
        self.assertIn("| 56 + 0 | 16.24 | 10.336 | 103.65 | 3.65 |", output)
        self.assertIn("| 60 + 0 | 17.40 | 9.176 | 111.05 | 11.05 |", output)
        self.assertIn("| 64 + 0 | 18.56 | 8.016 | 118.45 | 18.45 |", output)
        self.assertIn("| 48 + 48 | 13.92 | 12.656 | 177.68 | 77.68 |", output)
        text = " ".join(output.split())
        self.assertIn("25.71 GiB per rank", text)
        self.assertIn("258.53 to 162.56 GiB against one 32 GiB node guard", text)
        self.assertIn("88.84 ms over 48 GPU slots or 66.63 ms over 60", text)
        self.assertIn("9.582 GiB on rank 2", text)
        self.assertIn("21,120 output sets", text)

    def test_window_counts_and_headroom(self):
        first = cost.read(cost.ROOT, cost.DEEP_INPUTS)
        window = cost.read(cost.ROOT, cost.DEEP_WINDOW)
        for field, value in (
            ("min_reduction_free_bytes", 8 * cost.GIB - 1),
            ("rng_checks", 9239),
            ("verified_slots", 2639),
            ("ooms", 1),
            ("retries", False),
        ):
            with (
                self.subTest(field=field),
                patch.dict(window["slot_memory"][2], {field: value}),
                self.assertRaises(ValueError),
            ):
                cost.deep(window, first)

    def test_modified_file(self):
        for name in cost.PINS:
            with (
                self.subTest(name=name),
                patch.object(cost.Path, "read_bytes", return_value=b"{}"),
                self.assertRaises(ValueError),
            ):
                cost.read(cost.ROOT, name)

    def test_invalid_evidence_even_after_file_verification(self):
        for name, path in (
            ("tpf-replay-cache-768", ("timings", "paired_total_saved_ms")),
            ("tpf-slot-768-window", ("slot_memory", 5, "retained_bytes")),
            ("tpf-slot-768-inputs", ("per_rank_update", 39, "min_host_headroom_bytes")),
        ):
            receipts = {k: cost.read(cost.ROOT, k) for k in cost.PINS}
            row = receipts[name]
            for key in path[:-1]:
                row = row[key]
            row[path[-1]] = 0
            with (
                self.subTest(name=name),
                patch.object(cost, "read", side_effect=list(receipts.values())),
                self.assertRaises(ValueError),
            ):
                cost.report()
