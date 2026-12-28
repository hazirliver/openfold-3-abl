"""Synthetic startup, same-stream ordering and redaction tests."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scripts.openbind.profiling import stack_patterns as sp
from scripts.openbind.profiling import test_stack_kernels as toy


class PatternsTest(unittest.TestCase):
    def setUp(self):
        self.db = db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        toy.fixture(db)
        db.execute(f"ALTER TABLE {toy.KERNEL} ADD COLUMN streamId INTEGER DEFAULT 17")
        db.execute(
            "UPDATE StringIds SET value='PRIVATE::elementwise_kernel<"
            "MulFunctor<c10::BFloat16>>' WHERE id=12"
        )
        db.execute(
            "INSERT INTO StringIds VALUES (14,'PRIVATE::direct_copy_kernel_cuda"
            "<c10::BFloat16,float,LoadWithCast>')"
        )
        db.execute(
            f"UPDATE {toy.KERNEL} SET demangledName=14 WHERE correlationId%1000=7"
        )
        # A different stream has a kernel between the multiply and the copy.
        self.add(53001, 605, 640, 41, 33)
        db.commit()

    def add(self, cid, a, duration, grid, stream):
        self.db.execute(
            f"INSERT INTO {toy.API} VALUES (?,?,?,?,1,0)",
            (1540, 1542, toy.MAIN, cid),
        )
        self.db.execute(
            f"INSERT INTO {toy.KERNEL} VALUES (?,?,?,0,3,?,NULL,11,?,1,1,128,1,1,?)",
            (1000 + a, 1000 + a + duration, toy.PID, cid, grid, stream),
        )

    def proof(self):
        ref = sp.sk.extract(self.db, toy.JOB)
        return ref, sp.patterns(self.db, toy.JOB, sp.fingerprint(ref))

    def test_separate_phases_and_neighbors(self):
        ref, row = self.proof()
        sp.validate(row, ref)
        self.assertEqual(row["totals"]["kernels"], 44)
        self.assertEqual(row["totals"]["work_ms"], ref["totals"]["work_ms"])
        bw, trunk = [row["phases"][p] for p in sp.PHASES]
        mul, cast = [bw[k]["top"][0] for k in ("pointwise", "copy_cast")]
        self.assertEqual(mul["geometry"], [64, 1, 1, 128, 1, 1])
        self.assertEqual((mul["types"], mul["op"]), (["bf16"], "mul"))
        self.assertEqual((cast["types"], cast["op"]), (["bf16", "fp32"], "cast_path"))
        self.assertEqual(mul["step_calls"], [1] * 5)
        self.assertEqual(mul["step_ms"], [60 / 1e6] * 5)
        self.assertEqual(cast["work_ms"], 150 / 1e6)
        (pair,) = mul["pairs"]
        self.assertEqual(pair["calls"], 5)
        self.assertEqual(pair["before"]["family"], "gemm")
        self.assertEqual(pair["after"]["symbol"], cast["symbol"])
        self.assertEqual(cast["pairs"][0]["after"], {})
        other = trunk["pointwise"]["top"][0]
        self.assertEqual(other["symbol"], mul["symbol"])
        self.assertEqual(other["step_calls"], [1, 4, 2, 3, 3])
        self.assertEqual(other["pairs"][0]["before"], {})
        self.assertEqual(other["pairs"][0]["after"], {})
        self.assertNotIn("PRIVATE", json.dumps(row))
        self.assertNotIn("stream", json.dumps(row))

    def test_top_shapes_and_pairs_rank_by_work(self):
        for i in range(9):
            self.add(54000 + i, 550 + i, i or 500, 400 + i, 50 + i)
        self.db.execute(
            f"UPDATE {toy.KERNEL} SET demangledName=12 WHERE correlationId>=54000"
        )
        self.db.execute(
            f"UPDATE {toy.KERNEL} SET gridX=correlationId WHERE correlationId%1000=5"
        )
        ref, row = self.proof()
        group = row["phases"]["backward"]["pointwise"]
        self.assertEqual(
            group["work_ms"],
            ref["phases"]["backward"]["families"]["pointwise"]["work_ms"],
        )
        self.assertEqual(len(group["top"]), 8)
        self.assertEqual(group["other"], dict(calls=2, work_ms=3 / 1e6))
        a, b = group["top"][:2]
        self.assertEqual(a["step_calls"], [1, 0, 0, 0, 0])
        self.assertEqual(a["work_ms"], 500 / 1e6)
        self.assertEqual(b["calls"], 5)
        self.assertEqual(len(b["pairs"]), 3)
        self.assertEqual(b["other_pairs"], dict(calls=2, work_ms=120 / 1e6))

    def test_report_uses_only_reconciled_rows(self):
        ref, row = self.proof()
        md = sp.report(row, ref)
        self.assertIn("Backward · pointwise", md)
        self.assertIn("mul bf16", md)
        self.assertNotIn("PRIVATE", md)
        row["phases"]["backward"]["pointwise"]["calls"] += 1
        with self.assertRaises(ValueError):
            sp.report(row, ref)

    def test_trace_and_tie_guards(self):
        ref, expected = self.proof()
        self.db.execute(
            f"CREATE TABLE {sp.sk.KIND}DRIVER AS SELECT * FROM {toy.API}"
            " WHERE correlationId=1005"
        )
        self.assertEqual(sp.patterns(self.db, toy.JOB, sp.fingerprint(ref)), expected)
        with self.assertRaises(ValueError):
            sp.patterns(self.db, toy.JOB + 1, sp.fingerprint(ref))
        for query in (
            f"DELETE FROM {toy.API} WHERE correlationId=1006",
            f"UPDATE {toy.KERNEL} SET streamId=NULL WHERE correlationId=1006",
            f"UPDATE {toy.KERNEL} SET start=1530 WHERE correlationId=1006",
        ):
            with self.subTest(query=query), self.assertRaises(ValueError):
                self.db.execute(query)
                self.proof()
            self.db.rollback()

    def test_reject_invalid_output(self):
        ref, value = self.proof()
        for path, bad in (
            (("reference_sha256",), "0" * 64),
            (("rank",), False),
            (("totals", "work_ms"), 0.0),
            (("phases", "backward", "kernels"), 0),
            (("steps", 0), 231),
            (("extra",), "PRIVATE"),
        ):
            data = deepcopy(value)
            dest = data
            for field in path[:-1]:
                dest = dest[field]
            dest[path[-1]] = bad
            with self.subTest(path=path), self.assertRaises(ValueError):
                sp.validate(data, ref)
        for key, bad in (
            ("op", "PRIVATE"),
            ("types", ["PRIVATE"]),
            ("symbol", "PRIVATE"),
            ("geometry", [1, 1, 1, 2048, 1, 1]),
            ("step_calls", [1, 1, True, 1, 1]),
            ("step_ms", [0.0] * 5),
            ("work_ms", float("nan")),
            ("calls", 10),
            ("other_pairs", dict(calls=1, work_ms=1.0)),
            ("extra", 1),
        ):
            data = deepcopy(value)
            data["phases"]["backward"]["pointwise"]["top"][0][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                sp.validate(data, ref)
        pair = value["phases"]["backward"]["pointwise"]["top"][0]["pairs"][0]
        pair["before"]["path"] = "PRIVATE"
        with self.assertRaises(ValueError):
            sp.validate(value, ref)

    def test_standalone_roundtrip(self):
        ref, expected = self.proof()
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = folder / "PRIVATE ?.sqlite"
        target = sqlite3.connect(path)
        self.db.backup(target)
        target.close()
        raw = path.read_bytes()
        saved = folder / "ref.json"
        saved.write_text(json.dumps(ref))
        python = [sys.executable, "-B", "-S"]
        module = python + [str(Path(sp.__file__).resolve())]
        src = subprocess.check_output([*module, "--emit", saved], cwd=folder, env={})
        result = subprocess.check_output(
            [*python, "-", path, str(toy.JOB)], input=src, cwd=folder, env={}
        )
        self.assertEqual(json.loads(result), expected)
        checked = subprocess.check_output(
            [*module, "--check", saved], input=result, cwd=folder, env={}
        )
        self.assertEqual(json.loads(checked), expected)
        self.assertEqual(raw, path.read_bytes())
        for args, payload in (
            ([*python, "-", path, "7"], src),
            (
                [*module, "--check", saved],
                result.replace(b'"rank":', b'"rank":"PRIVATE","rank":'),
            ),
        ):
            failure = subprocess.run(
                args, input=payload, cwd=folder, env={}, capture_output=True
            )
            self.assertNotEqual(failure.returncode, 0)
            self.assertFalse(failure.stdout)
            self.assertNotIn(b"PRIVATE", failure.stderr)
