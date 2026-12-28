"""Synthetic five-update indexing receipts. No training imports or jobs."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling.index16_proof import collect


def rows(rank):
    return [
        dict(
            rank=rank,
            step=step,
            exact=1,
            rng_equal=1,
            calls=1,
            indices=100 + rank,
            helpers=4,
            reference_splits=4,
            groups=12,
            fallbacks=1,
            fallback_groups=2,
            batch_calls=1,
            batch_fallbacks=1,
            batch_tables=6,
            batch_groups=5,
        )
        for step in range(201, 206)
    ]


class Proof(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.attempt = self.root / "attempt"
        for rank in reversed(range(16)):
            path = self.path(rank)
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(rows(rank)))

    def path(self, rank):
        return self.attempt / f"rank-{rank}" / "index-checks.json"

    def test_order_and_totals(self):
        (self.path(0).parent / "update-checks.json").touch()
        proof = collect(self.attempt, 4)
        self.assertEqual(proof["per_rank"], [rows(rank) for rank in range(16)])
        self.assertEqual(
            proof["index"],
            dict(
                calls=80,
                indices=8600,
                helpers=320,
                reference_splits=320,
                groups=960,
                fallbacks=80,
                fallback_groups=160,
                batch_calls=80,
                batch_fallbacks=80,
                batch_tables=480,
                batch_groups=400,
            ),
        )

    def test_first_dispatch(self):
        data = rows(0)
        data[0].update(helpers=6, reference_splits=6, batch_fallbacks=2)
        self.path(0).write_text(json.dumps(data))
        self.assertEqual(collect(self.attempt, 6)["index"]["helpers"], 322)
        for bad in (4, 6.0, "6", True, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                collect(self.attempt, bad)

    def test_missing_or_extra_receipt(self):
        path = self.path(10)
        path.unlink()
        with self.assertRaises(ValueError):
            collect(self.attempt, 4)
        path.write_text(json.dumps(rows(10)))
        for extra in (self.path(16), self.path("02"), path.with_suffix(".json.bak")):
            extra.parent.mkdir(exist_ok=True)
            extra.write_text(json.dumps(rows(2)))
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                collect(self.attempt, 4)
            extra.unlink()
            if extra.parent != path.parent:
                extra.parent.rmdir()

    def test_symlinks(self):
        for original in (self.attempt, self.path(2).parent, self.path(10)):
            moved = original.rename(self.root / "elsewhere")
            original.symlink_to(moved)
            with self.subTest(original=original), self.assertRaises(ValueError):
                collect(self.attempt, 4)
            original.unlink()
            moved.rename(original)

    def test_hardlink(self):
        (self.root / "another").hardlink_to(self.path(10))
        with self.assertRaises(ValueError):
            collect(self.attempt, 4)

    def test_bad_coverage(self):
        data = rows(15)
        for malformed in (rows(14), data[:-1], data + data[:1], data[:-1] + data[:1]):
            self.path(15).write_text(json.dumps(malformed))
            with self.assertRaises(ValueError):
                collect(self.attempt, 4)
        raw = json.dumps(data).replace('"calls": 1', '"calls": 0, "calls": 1', 1)
        self.path(15).write_text(raw)
        with self.assertRaises(ValueError):
            collect(self.attempt, 4)

    def test_bad_counts(self):
        for field, bad in (
            ("calls", True),
            ("exact", 0),
            ("rng_equal", 0),
            ("reference_splits", 6),
            ("batch_groups", 7),
            ("batch_tables", 6.0),
            ("batch_calls", 2),
            ("batch_fallbacks", -1),
            ("fallback_groups", 13),
        ):
            data = rows(15)
            data[-1][field] = bad
            self.path(15).write_text(json.dumps(data))
            with self.subTest(field=field), self.assertRaises(ValueError):
                collect(self.attempt, 4)

    def test_no_accepted_work(self):
        for change in (
            dict(batch_calls=0, batch_fallbacks=2, batch_groups=0),
            dict(fallbacks=4, fallback_groups=12),
        ):
            for rank in range(16):
                self.path(rank).write_text(json.dumps([r | change for r in rows(rank)]))
            with self.subTest(change=change), self.assertRaises(ValueError):
                collect(self.attempt, 4)
            self.path(15).write_text(json.dumps(rows(15)))
            self.assertEqual(collect(self.attempt, 4)["index"]["calls"], 80)
