"""Test atom attention intervals, transfer sizes and the isolated trace reader."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import atom_attention_cost as cost
from scripts.openbind.profiling import backward_streams as reader
from scripts.openbind.profiling import test_stack_kernels as toy


def example(p):
    def launch(code, factor):
        return ["op", code, [factor * p, 1, 1], 0], 1

    gemm = ["gemm", "g", [1, 1, 4 * p], 0], 1
    add = launch("c3bd36e3d4421e57", 64)
    front = [
        launch("1eb555b4a349d3bb", 128),
        gemm,
        add,
        add,
        launch("254bc7963210d70d", 16),
        launch("f428dd0b489f5b42", 64),
        gemm,
    ]
    copy = ["DtoD", None, [], 65536 * p], 1
    return [
        *front,
        launch("f428dd0b489f5b42", 16),
        *[gemm] * 11,
        launch("c49df06dd5781f05", 16),
        launch("3b6f8f6e8c6b690e", 16),
        *[copy] * 4,
        launch("57e0f50babb6e86b", 1),
        *[copy] * 3,
        launch("0aa8b4c1334f6fd2", 128),
    ]


class AtomTiming(unittest.TestCase):
    def test_intervals(self):
        self.assertEqual([cost.padded(n) for n in (31, 32, 33)], [32, 32, 64])
        widths = [(k, len(v)) for k, v in cost.spans(cost.BACK, example(32), 32)]
        self.assertEqual(
            widths, [("front", 7), ("adds", 2), ("grad", 23), ("copies", 7)]
        )

    def test_phase_and_shape(self):
        seq = example(64)
        for phase, rows in (
            (cost.FORWARD, seq),
            (cost.BACK, seq[1:]),
            (cost.BACK, seq[:-1]),
            (cost.BACK, seq[:9] + seq[10:]),
        ):
            with self.assertRaises(ValueError):
                list(cost.spans(phase, rows, 64))
        seq[-2][0][-1] -= 4
        with self.assertRaises(ValueError):
            list(cost.spans(cost.BACK, seq, 64))

    def test_reader(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = tmp / "PRIVATE ?.sqlite"
        with closing(sqlite3.connect(path)) as db:
            toy.fixture(db)
            for suffix in ("KERNEL", "MEMCPY", "MEMSET"):
                db.execute(
                    f"ALTER TABLE {toy.sk.KIND}{suffix} "
                    "ADD COLUMN streamId INTEGER DEFAULT 55139"
                )
            db.commit()
            ref = toy.sk.extract(db, 9359)
        with (
            patch.object(reader.base, "references", return_value=[ref]),
            patch.dict(reader.base.PINS, kernels=reader.sp.fingerprint(ref)),
        ):
            source = reader.emit()
        before = path.read_bytes()
        command = [sys.executable, "-BS", "-", path, "9359"]
        result = subprocess.check_output(
            command, input=source, text=True, cwd=tmp, env={}
        )
        self.assertEqual(before, path.read_bytes())
        self.assertNotIn("PRIVATE", result)
        self.assertNotIn("55139", result)
        data = json.loads(result)
        self.assertEqual(data["reference"], reader.sp.fingerprint(ref))
        self.assertTrue(data["events"])
        with self.assertRaises(ValueError):
            cost.collect(data)

    def test_receipt(self):
        row = json.loads(
            (cost.sizes.ROOT / "atom-attention-768-cost.json").read_bytes()
        )
        self.assertIn("52.9%", cost.report(row))
        row["rows"][0]["ns"]["copies"] -= 1
        with self.assertRaises(ValueError):
            cost.report(row)
