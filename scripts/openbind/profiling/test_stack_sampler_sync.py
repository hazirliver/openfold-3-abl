"""Intervals, launch ownership, and scalar-copy adjacency for the 9359 reader."""

import json
import unittest
from itertools import combinations

from scripts.openbind.profiling import stack_sampler_sync as reader


class Windows(unittest.TestCase):
    def test_overlap(self):
        spans = [(0, 3), (1, 2), (2, 5), (7, 9), (11, 12), (12, 13)]
        merged = reader.union(spans)
        self.assertEqual(merged, [(0, 5), (7, 9), (11, 13)])
        for a, b in combinations(range(15), 2):
            expected = sum(any(x <= i < y for x, y in spans) for i in range(a, b))
            self.assertEqual(reader.overlap(merged, a, b), expected)

    def setUp(self):
        self.key = (10, 200, 233, reader.PHASE)
        self.calls = [
            (10, 12, 1, 9, "copy", 0, "RUNTIME"),
            (11, 12, 1, 9, "copy", 0, "DRIVER"),
            (12, 50, 1, 10, "sync", 0, "RUNTIME"),
            (80, 82, 1, 11, "copy", 0, "RUNTIME"),
            (83, 100, 1, 12, "sync", 0, "RUNTIME"),
        ]
        self.gpu = [
            (10, 20, False),
            (16, 29, False),
            (30, 40, True),
            (55, 60, True),
            (93, 99, True),
            (100, 110, True),
        ]
        self.transfers = {9: (30, 40, 1), 11: (93, 99, 8)}

    def parse(self):
        return reader.markerspan(self.key, 1, self.calls, self.transfers, self.gpu)

    def test_busy_and_empty_time(self):
        data = self.parse()
        self.assertEqual(
            data["rows"],
            [[1, 10, 2, 38, 17, 10, 11, 5, 1], [8, 6, 2, 17, 0, 6, 11, 0, 1]],
        )
        self.assertEqual(data["host_ns"], 190)
        self.assertEqual(data["prior_ns"], 19)
        self.assertEqual(data["current_ns"], 31)
        self.assertEqual(data["gap_ns"], 140)

    def test_clip_gap(self):
        self.gpu[2] = (30, 50, True)
        self.gpu[3] = (93, 94, True)
        self.assertEqual(self.parse()["rows"][0][7], 33)

    def test_reject_different_thread(self):
        self.calls[2] = (12, 50, 2, 10, "sync", 0, "RUNTIME")
        with self.assertRaises(ValueError):
            self.parse()

    def test_reject_intervening_launch(self):
        self.calls.insert(2, (11, 12, 1, 7, "kernel", 0, "RUNTIME"))
        with self.assertRaises(ValueError):
            self.parse()

    def test_reject_overlapping_owners(self):
        self.gpu.append((25, 30, True))
        with self.assertRaises(ValueError):
            self.parse()

    def test_reject_copy_later_than_sync(self):
        self.transfers[9] = (30, 51, 1)
        with self.assertRaises(ValueError):
            self.parse()

    def test_read_only(self):
        code = reader.emit()
        self.assertIn("immutable=1", code)
        self.assertIn("query_only=ON", code)
        self.assertIn("fingerprint(original)==expected", code.replace(" ", ""))

    def test_receipt(self):
        root = reader.evidence.audit.ROOT
        data = json.loads((root / "stack-sampler-sync.json").read_bytes())
        text = reader.report(data)
        self.assertIn("| All | 81 | 0.184 | 121.345 | 105.543 | 13.284 | 2.517 |", text)
        rows = data["updates"][0]["rows"]
        rows[1], rows[5] = rows[5], rows[1]
        with self.assertRaises(ValueError):
            reader.validate(data, candidate=True)


if __name__ == "__main__":
    unittest.main()
