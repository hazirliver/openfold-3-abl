"""Synthetic five-window decompositions using the original guard fixture."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scripts.openbind.profiling import stack_step_cost as cost
from scripts.openbind.profiling import test_stack_kernels as toy


class StepCost(unittest.TestCase):
    def setUp(self):
        db = self.db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        toy.fixture(db)
        # Add 2 ns/step to GEMM and subtract 1 ns/step from pointwise.
        db.execute(
            f"UPDATE {toy.KERNEL} SET end=end+2*(correlationId/1000) "
            "WHERE correlationId%1000=5"
        )
        db.execute(
            f"UPDATE {toy.KERNEL} SET end=end-correlationId/1000 "
            "WHERE correlationId%1000=6"
        )
        db.commit()
        self.rows = [
            dict(
                step=s,
                height=987654 + (s - 233) * 1000,
                calls=32,
                graphs=1,
                backend="inductor",
                threads=2,
                rank=0,
                smoke=False,
            )
            for s in range(201, 245)
        ]

    def read(self):
        ref = cost.sk.extract(self.db, toy.JOB)
        return ref, cost.step_cost(self.db, toy.JOB, cost.fingerprint(ref), self.rows)

    def test_signed_variance_and_private_fit(self):
        ref, data = self.read()
        self.assertEqual(data["reference_sha256"], cost.fingerprint(ref))
        self.assertEqual(
            data["height_fit"],
            dict(
                r=1.0, ms_per_1000=1e-6, leave_one_out_min=1e-6, leave_one_out_max=1e-6
            ),
        )
        self.assertEqual(data["geometry"]["fixed"]["variance_pct"], 100)
        self.assertEqual(data["geometry"]["transfers"]["step_calls"], [1] * 5)
        self.assertEqual(data["families"]["DtoH"]["step_ms"], [10 / 1e6] * 5)
        gemm, point = data["top"]
        self.assertEqual(gemm["shapes"], 2)
        self.assertEqual(gemm["variance_pct"], 200)
        self.assertEqual(point["variance_pct"], -100)
        self.assertEqual(gemm["step_ms"], [(90 + 2 * i) / 1e6 for i in range(1, 6)])
        for token in (
            "987654",
            "PRIVATE",
            "streamId",
            "correlationId",
            "gridX",
            "inductor",
        ):
            self.assertNotIn(token, json.dumps(data))

    def add(self, symbol, index):
        cid = 100000 + index
        self.db.execute(
            f"INSERT INTO {toy.API} VALUES (1522,1525,?,?,1,0)", (toy.MAIN, cid)
        )
        self.db.execute(
            f"INSERT INTO {toy.KERNEL} VALUES "
            "(1563,1568,?,0,3,?,NULL,?,128,1,1,128,1,1)",
            (toy.PID, cid, symbol),
        )

    def test_geometry_before_symbol_merging(self):
        # The first GEMM has one call each update, but five different grids.
        self.db.execute(
            f"UPDATE {toy.KERNEL} SET gridX=correlationId WHERE correlationId%1000=5"
        )
        self.add(11, 1)
        ref, data = self.read()
        gemms = [row for row in data["top"] if row["family"] == "gemm"]
        self.assertEqual(len({r["symbol"] for r in gemms}), 1)
        self.assertEqual(
            {r["mode"]: r["shapes"] for r in gemms},
            {"intermittent": 5, "varying_count": 1},
        )
        self.assertEqual(
            data["geometry"]["varying_count"]["step_calls"], [2, 1, 1, 1, 1]
        )
        self.assertEqual(data["geometry"]["intermittent"]["step_calls"], [1] * 5)
        self.assertEqual(
            sum(r["calls"] for r in data["steps"]), ref["phases"]["backward"]["calls"]
        )

    def test_remainder(self):
        for i in range(100, 130):
            self.db.execute(
                "INSERT INTO StringIds VALUES (?,?)", (i, f"PRIVATE::nvjet_{i}")
            )
            self.add(i, i)
        _, data = self.read()
        self.assertEqual(len(data["top"]), cost.LIMIT)
        self.assertGreater(sum(data["other_kernels"]["step_calls"]), 0)
        share = sum(r["variance_pct"] for r in data["top"])
        self.assertAlmostEqual(
            share + data["other_kernels"]["variance_pct"], 100, places=6
        )

    def test_reject_changed_trace_chunk_and_payload(self):
        ref, data = self.read()
        for path, bad in (
            (("reference_sha256",), "a" * 64),
            (("rank",), False),
            (("families", "gemm", "step_calls", 0), 1),
            (("geometry", "fixed", "variance_pct"), 0),
            (("top", 0, "symbol"), "PRIVATE"),
            (("top", 0, "extra"), "PRIVATE"),
            (("top", 1, "mode"), "intermittent"),
            (("steps", 2, "host_ms"), 1.0),
            (("other_kernels", "step_ms", 1), 1.0),
            (("height_fit", "r"), 1.5),
            (("height_fit", "ms_per_1000"), 2.0),
            (("height_fit", "extra"), "PRIVATE"),
        ):
            row = deepcopy(data)
            dest = row
            for k in path[:-1]:
                dest = dest[k]
            dest[path[-1]] = bad
            with self.subTest(path=path), self.assertRaises(ValueError):
                cost.validate(row, ref)
        for change in (
            dict(rank=1),
            dict(step=205),
            dict(calls=31),
            dict(graphs=True),
            dict(height=0),
            dict(backend="other"),
            dict(extra=2),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                cost.heights([self.rows[0] | change, *self.rows[1:]])
        with self.assertRaises(ValueError):
            cost.heights(self.rows[:-1])
        with self.assertRaises(ValueError):
            cost.heights([r | dict(height=1) for r in self.rows])
        self.db.execute(f"UPDATE {toy.KERNEL} SET end=end+1 WHERE correlationId=1005")
        with self.assertRaises(ValueError):
            cost.step_cost(self.db, toy.JOB, cost.fingerprint(ref), self.rows)

    def test_standalone_read_only(self):
        ref, data = self.read()
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "PRIVATE ?.sqlite"
        chunks = root / "PRIVATE.json"
        chunks.write_text(json.dumps(self.rows))
        target = sqlite3.connect(path)
        self.db.backup(target)
        target.close()
        before = path.read_bytes()
        code = cost.emit(ref)

        def run(job):
            return subprocess.run(
                [sys.executable, "-B", "-S", "-", path, str(job), chunks],
                env={},
                cwd=root,
                input=code,
                text=True,
                capture_output=True,
            )

        result = run(toy.JOB)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), data)
        self.assertEqual(before, path.read_bytes())
        self.assertNotEqual(run(toy.JOB + 1).returncode, 0)
        chunks.write_text(chunks.read_text().replace('"rank":', '"rank":0,"rank":', 1))
        bad = run(toy.JOB)
        self.assertFalse(bad.stdout)
        self.assertEqual(bad.stderr.strip(), "Kernel cost verification failed")
