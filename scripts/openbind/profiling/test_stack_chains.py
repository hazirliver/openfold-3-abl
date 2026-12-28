"""Read-only extraction over synthetic traces and exact nested counts."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import stack_chains as sc
from scripts.openbind.profiling import test_stack_kernels as toy


def stream(text, *, phase="backward", step=233, stream=1, t=0):
    for i, tag in enumerate(text):
        part = (step * 100, step * 100 + 50, step, phase)
        start = t + i * 100
        yield stream, start, start + i + 1, part, sc.KEYS.get(tag, ())


class Sequences(unittest.TestCase):
    def test_nested_disjoint_counts(self):
        for count in range(1, 6):
            data = sc.scan(stream("CCBBG" * count + "CBBGBBG"))
            row = data["phases"]["backward"]["bf16"]["total"]
            sc.inspect_row(row, "bf16")
            self.assertEqual(row["pairs"], count + 2)
            self.assertEqual(row["matches"], count + 1)
            self.assertEqual(row["full"], count)
            self.assertEqual(row["doublets"], count // 2)
            cost = sum(10 * i + 7 for i in range(count))
            self.assertEqual(row["full_copy_ns"], cost)
            self.assertEqual(row["first_ns"] + row["second_ns"], cost + 10 * count + 5)

    def test_no_crossing_boundaries(self):
        first = list(stream("CCBB"))
        for suffix in (
            stream("G", step=234, t=500),
            stream("G", stream=2, t=500),
            stream("G", phase="aux_heads", t=500),
            stream("-G", t=500),
        ):
            result = sc.scan([*first, *suffix])
            self.assertEqual(result["phases"]["backward"]["bf16"]["total"]["pairs"], 0)
        data = sc.scan([*first, *stream("G", stream=2, t=325), *stream("G", t=500)])
        self.assertEqual(data["phases"]["backward"]["bf16"]["total"]["full"], 1)
        with self.assertRaises(ValueError):
            sc.scan([*first, *stream("G", t=300)])
        # A different block size with the same symbol is a different launch.
        x = list(stream("CCBBG"))
        f, digest, _ = x[-1][-1]
        x[-1] = (*x[-1][:-1], (f, digest, (2, 66, 1, 128, 1, 1)))
        self.assertFalse(sc.scan(x)["phases"]["backward"]["bf16"]["total"]["pairs"])

    def test_post_copy_has_separate_cost(self):
        data = sc.scan(stream("MFFHFNMFFH-FN", phase="aux_heads"))
        row = data["phases"]["aux_heads"]["fp32"]["total"]
        sc.inspect_row(row, "fp32")
        self.assertEqual((row["matches"], row["full"]), (2, 1))
        self.assertEqual(row["first_ns"] + row["second_ns"], 2 + 3 + 8 + 9)
        self.assertEqual(row["full_copy_ns"], 2 + 3)
        self.assertEqual((row["full_gemm_ns"], row["gemm_ns"]), (4, 4 + 10))
        self.assertEqual((row["post_copy_ns"], row["norm_ns"]), (5, 6))
        self.assertEqual(row["shape_ns"], 2 + 3 + 5 + 8 + 9 + 12)


class ChainReader(unittest.TestCase):
    def setUp(self):
        db = self.db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        toy.fixture(db)
        db.execute(f"ALTER TABLE {toy.KERNEL} ADD COLUMN streamId INTEGER DEFAULT 3")
        keys, ids = {}, {}
        names = dict(
            B="direct_copy_kernel_cuda<BFloat16>",
            F="direct_copy_kernel_cuda<float>",
            C="bfloat16_copy_kernel_cuda<float>",
            M="elementwise_kernel<MulFunctor<float>>",
            N="layer_norm",
            G="nvjet_gemm_b",
            H="nvjet_gemm_f",
        )
        for ident, (tag, raw) in enumerate(names.items(), 30):
            family, _, geo = sc.KEYS[tag]
            symbol = "PRIVATE::" + raw
            db.execute("INSERT INTO StringIds VALUES (?,?)", (ident, symbol))
            ids[tag] = ident
            keys[tag] = (*toy.sk.symbol(symbol, geo), geo)
            self.assertEqual(keys[tag][0], family)
        self.enterContext(patch.dict(sc.KEYS, keys))
        for base in range(1000, 6000, 1000):
            for offset, text in [(361, "MFFHFN"), (550, "CCBBGCCBBGMFFHFN")]:
                for i, tag in enumerate(text):
                    a = base + offset + 2 * i
                    cid = 50000 + a
                    db.execute(
                        f"INSERT INTO {toy.API} VALUES (?,?,?,?,1,0)",
                        (a, a + 1, toy.WORKER, cid),
                    )
                    t = base + offset + 1 + 5 * i
                    db.execute(
                        f"INSERT INTO {toy.KERNEL} VALUES "
                        "(?,?,?,0,3,?,NULL,?,?,?,?,?,?,?,?)",
                        (t, t + 3, toy.PID, cid, ids[tag], *keys[tag][2], 91),
                    )
        db.commit()
        ref = toy.sk.extract(db, 9359)
        patterns = sc.sp.patterns(db, 9359, sc.sp.fingerprint(ref))
        self.refs = ref, patterns
        self.args = sc.evidence(*self.refs)

    def test_bound_to_both_references(self):
        for job, args in (
            (9358, self.args),
            (9359, ("0" * 64, *self.args[1:])),
            (9359, (self.args[0], "1" * 64, self.args[2])),
        ):
            with self.assertRaises(ValueError):
                sc.extract_chains(self.db, job, *args)
        ref, patterns = deepcopy(self.refs)
        patterns["phases"]["backward"]["copy_cast"]["top"][0]["work_ms"] += 1.0
        with self.assertRaises(ValueError):
            sc.emit(ref, patterns)

    def test_reject_unreconciled_rows(self):
        data = sc.extract_chains(self.db, 9359, *self.args)
        sc.validate(data, *self.refs)
        for field, delta in (
            ("pairs", 1),
            ("first_ns", 1),
            ("shape_calls", 1),
            ("shape_ns", 1),
            ("full_copy_ns", 1),
            ("doublets", 1),
            ("gemm_ns", 1000000),
            ("post_copy_ns", 1),
        ):
            bad = deepcopy(data)
            item = bad["phases"]["backward"]["bf16"]
            for r in (item["total"], item["by_step"][0]):
                r[field] += delta
            with self.subTest(field=field), self.assertRaises(ValueError):
                sc.report(bad, *self.refs)
        for field, value in (("full", True), ("extra", "PRIVATE"), ("lead_ns", 0.0)):
            bad = deepcopy(data)
            bad["phases"]["aux_heads"]["fp32"]["by_step"][0][field] = value
            with self.assertRaises(ValueError):
                sc.validate(bad, *self.refs)
        data["rank"] = False
        with self.assertRaises(ValueError):
            sc.validate(data, *self.refs)

    def test_read_only_standalone(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = folder / "PRIVATE ?.sqlite"
        target = sqlite3.connect(path)
        self.db.backup(target)
        target.close()
        before = path.read_bytes()
        script = sc.emit(*self.refs).encode()
        self.assertNotIn(b"PRIVATE", script)
        cmd = [sys.executable, "-B", "-S", "-", path, "9359"]
        raw = subprocess.check_output(cmd, cwd=folder, input=script, env={})
        self.assertEqual(path.read_bytes(), before)
        self.assertNotIn(b"PRIVATE", raw)
        data = json.loads(raw)
        self.assertEqual(data, sc.extract_chains(self.db, 9359, *self.args))
        for phase, cases in sc.CASES.items():
            for dtype in cases:
                row = data["phases"][phase][dtype]["total"]
                self.assertEqual(row["full"], 10 if dtype == "bf16" else 5)
                self.assertEqual(row["full_copy_ns"], row["full"] * 6)
        md = sc.report(data, *self.refs)
        self.assertIn("5 disjoint", md)
        self.assertNotIn("PRIVATE", md)
        self.assertNotIn(sc.KEYS["B"][1], md)
        for args in ([*cmd[:-1], "9358"], [*cmd[:-2], folder / "PRIVATE", "9359"]):
            failure = subprocess.run(
                args, cwd=folder, input=script, env={}, capture_output=True
            )
            self.assertNotEqual(failure.returncode, 0)
            self.assertFalse(failure.stdout)
            self.assertNotIn(b"PRIVATE", failure.stderr)
