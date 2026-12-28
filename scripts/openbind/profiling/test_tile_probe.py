"""Exercise the isolated coverage launcher and validate its numeric output."""

import json
import unittest
from unittest.mock import patch

from scripts.openbind.profiling import phase_followup, tile_probe
from scripts.openbind.profiling.test_tile_cost import fixture


class Trial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hashes = tile_probe.pins()

    def test_isolation(self):
        self.assertNotEqual(self.hashes["trace_rank.py"], tile_probe.TRACE)
        self.assertNotEqual(self.hashes["rerun.py"], tile_probe.LAUNCHER)
        for name, value in tile_probe.PINS.items():
            self.assertEqual(self.hashes[name], value)
        compile(tile_probe.emit(), "reader", "exec")
        with patch.object(tile_probe, "TRACE", "0" * 64), self.assertRaises(ValueError):
            tile_probe.pins()

    def test_join(self):
        path = phase_followup.ROOT / "stack-compile-768-phases.json"
        proof = dict(json.loads(path.read_bytes()), job=9700)
        rows = fixture()
        records = [
            dict(
                rank=rank,
                steps=[
                    dict(step=i, calls=32, coverage=row)
                    for i, row in enumerate(rank_rows, 201)
                ],
            )
            for rank, rank_rows in enumerate(rows)
        ]
        data = dict(observers=self.hashes, proof=proof, records=records)
        with patch.object(tile_probe, "pins", return_value=self.hashes):
            self.assertEqual(tile_probe.coverage(data, 9700), rows)
            self.assertIn("| 16 | 0.00% | 0.00% |", tile_probe.report(data, 9700))
            for bad in [
                dict(data, observers={}),
                dict(data, records=records[::-1]),
                dict(data, proof=dict(proof, compiled_calls=11263)),
                dict(data, proof=dict(proof, core_sha256="0" * 64)),
                dict(data, proof=dict(proof, job=9701)),
            ]:
                with self.assertRaises(ValueError):
                    tile_probe.coverage(bad, 9700)
            records[0]["steps"][0]["coverage"]["height"] += 1
            with self.assertRaises(ValueError):
                tile_probe.coverage(data, 9700)
