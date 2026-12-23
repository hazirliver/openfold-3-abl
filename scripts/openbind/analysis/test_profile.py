import json
import tempfile
import unittest
from pathlib import Path

from details import millis
from scripts.openbind.reports.simulate import simulate
from timeline import one, read, union


class ProfileTest(unittest.TestCase):
    def test_units(self):
        for amount in ("1.2ms", "1200us", "0.0012s", "1200000ns"):
            self.assertAlmostEqual(millis(amount), 1.2)
        with self.assertRaises(ValueError):
            millis("23MB")

    def test_overlaps(self):
        self.assertEqual(union([(3, 6), (0, 4), (1, 2), (10, 14), (14, 14)]), 10)
        self.assertEqual(union([]), 0)
        with self.assertRaises(ValueError):
            union([(2, 1)])

    def test_rank_and_gaps(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "trainer.jsonl"
            row = json.dumps(dict(rank=1, step=221, phase="ema"))
            p.write_text(row + "\n" + row + "\n")
            with self.assertRaises(ValueError):
                read(p, 0)
            rows = read(p, 1)
            for phase in ("ema", "wait"):
                with self.assertRaises(ValueError):
                    one(rows[221], phase)
            p.write_text(row + '\n{"rank":')
            with self.assertRaises(json.JSONDecodeError):
                read(p, 1)
        with self.assertRaises(ValueError):
            simulate({"222": {}})

    def test_zero_change(self):
        path = (
            Path(__file__).resolve().parents[3]
            / "docs/research/profiling/h100-20261223/exports/panel/M01-timeline.json"
        )
        d = json.loads(path.read_text())
        self.assertEqual(simulate(d), 0)
        self.assertAlmostEqual(
            simulate(d, {"create_msa_features": 0.2}), 650.941, places=3
        )
