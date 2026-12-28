"""Anonymous classification and accounting for the 9359 backward tail."""

import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scripts.openbind.profiling import stack_backward_symbols as symbols
from scripts.openbind.profiling import test_stack_backward_tail as prior

toy = prior.toy
RAW = "void at::native::parallel_cat_PRIVATE()"


class BackwardSymbols(unittest.TestCase):
    def setUp(self):
        prior.BackwardTail.setUp(self)
        self.db.execute("UPDATE StringIds SET value=? WHERE id=11", (RAW,))
        self.db.commit()

    def read(self):
        ref, timing = prior.BackwardTail.read(self)
        data = symbols.symbol_cost(self.db, prior.JOB, symbols.pins(ref, timing))
        self.assertIs(symbols.validate(data, ref, timing), data)
        return ref, timing, data

    def test_closed_categories(self):
        for raw, wanted in (
            (RAW, ("PyTorch", "concatenation")),
            ("void turbopairformer_sr_leaf_kernel()", ("TPF", "attention")),
            ("cuequivariance::batched_mm_fwd()", ("cuEq", "matrix product")),
            ("cudnn_sm90_conv2d_bwd", ("NVIDIA", "convolution")),
            ("at::cuda::PRIVATE", ("PyTorch", "unknown")),
            ("PRIVATE::parallel_cat", ("unknown", "unknown")),
            ("PRIVATE", ("unknown", "unknown")),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(symbols.hints(raw), wanted)

    def test_other_only_and_geometry(self):
        ref, timing, data = self.read()
        (row,) = data["symbols"]
        self.assertEqual(row["symbol"], hashlib.sha256(RAW.encode()).hexdigest()[:16])
        self.assertEqual(row["library"], "PyTorch")
        self.assertEqual(row["operation"], "concatenation")
        self.assertEqual(row["shapes"], 2)
        late, early = row["geometry"]
        self.assertEqual(late["grid"], [128, 1, 1])
        self.assertEqual(early["grid"], [64, 1, 1])
        self.assertEqual(early["block"], [128, 1, 1])
        for field, value in (
            ("calls", 2),
            ("tail_calls", 1),
            ("work_ms", 1800),
            ("solo_ms", 1200),
            ("tail_ms", 250),
        ):
            self.assertEqual(row[field], [value] * 5)
        self.assertEqual(early["solo_ms"], [600] * 5)
        self.assertEqual(early["tail_ms"], [0] * 5)
        self.assertEqual(late["tail_ms"], [250] * 5)
        self.assertEqual(data["remainder"]["symbols"], 0)
        text = symbols.render(data, ref, timing)
        self.assertIn("250.000 ms", text)
        self.assertIn("128×1×1", text)
        for private in (
            "PRIVATE",
            "at::",
            "parallel_cat",
            "demangledName",
            "correlationId",
            "gridX",
            str(1530 * prior.TICK),
        ):
            self.assertNotIn(private, text + json.dumps(data))

    def test_cross_phase_overlap_and_device_cutoff(self):
        # 120 ms of a clip-phase memset overlaps the last backward kernel.
        tick = prior.TICK
        self.db.execute(
            f"UPDATE {toy.API} SET start=?,end=? WHERE correlationId=1010",
            (1705 * tick, 1706 * tick),
        )
        self.db.execute(
            f"UPDATE {toy.sk.KIND}MEMSET SET start=?,end=? WHERE correlationId=1010",
            (1710 * tick, 1716 * tick),
        )
        # A backward copy submitted early finishes 180 ms after the last
        # kernel in update 234 and moves that update's cutoff accordingly.
        self.db.execute(
            f"UPDATE {toy.sk.KIND}MEMCPY SET start=?,end=? WHERE correlationId=2008",
            (2725 * tick, 2729 * tick),
        )
        _, _, data = self.read()
        row = data["symbols"][0]
        self.assertEqual(row["tail_calls"], [1] * 5)
        self.assertEqual(row["tail_ms"], [130, 70, 250, 250, 250])
        self.assertEqual(row["solo_ms"], [1080, 1400, 1200, 1200, 1200])

    def test_bounded_leaders_and_remainders(self):
        tick = prior.TICK
        for i in range(26):
            cid = 90000 + i
            ident = 11 if i < 5 else 100 + i
            if ident != 11:
                self.db.execute(
                    "INSERT INTO StringIds VALUES (?,?)", (ident, f"PRIVATE::{i}")
                )
            self.db.execute(
                f"INSERT INTO {toy.API} VALUES (?,?,?,?,1,0)",
                (1610 * tick, 1611 * tick, toy.WORKER, cid),
            )
            self.db.execute(
                f"INSERT INTO {toy.KERNEL} VALUES (?,?,?,0,3,?,NULL,?,?,1,1,128,1,1)",
                ((1640 + i) * tick, (1641 + i) * tick, toy.PID, cid, ident, 1024 + i),
            )
        ref, timing, data = self.read()
        self.assertEqual(len(data["symbols"]), symbols.LIMIT)
        top = data["symbols"][0]
        self.assertEqual(len(top["geometry"]), symbols.SHAPES)
        self.assertEqual(top["shapes"], 7)
        self.assertEqual(top["remainder"]["solo_ms"], [60, 0, 0, 0, 0])
        self.assertEqual(data["remainder"]["symbols"], 6)
        self.assertEqual(data["remainder"]["solo_ms"], [120, 0, 0, 0, 0])
        data["remainder"]["solo_ms"][0] -= 1
        with self.assertRaises(ValueError):
            symbols.validate(data, ref, timing)

    def test_untrusted_fields(self):
        ref, timing, data = self.read()
        for path, value in (
            (("rank",), False),
            (("family",), "gemm"),
            (("window_ms",), 500),
            (("reference_sha256",), "a" * 64),
            (("tail_sha256",), "b" * 64),
            (("steps", 4), 238),
            (("symbols", 0, "symbol"), "PRIVATE"),
            (("symbols", 0, "library"), "PRIVATE"),
            (("symbols", 0, "operation"), "PRIVATE"),
            (("symbols", 0, "extra"), "PRIVATE"),
            (("symbols", 0, "shapes"), 3),
            (("symbols", 0, "geometry", 0, "grid", 1), True),
            (("symbols", 0, "geometry", 0, "block", 0), -1),
            (("symbols", 0, "geometry", 1, "grid", 0), 128),
            (("symbols", 0, "geometry", 0, "calls", 0), True),
            (("symbols", 0, "geometry", 0, "tail_ms", 0), float("nan")),
            (("symbols", 0, "geometry", 0, "tail_calls", 0), 0),
            (("symbols", 0, "geometry", 0, "solo_ms", 0), 1.0),
            (("symbols", 0, "work_ms", 0), 1801.0),
            (("remainder", "symbols"), 1),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                bad = deepcopy(data)
                dst = bad
                for k in path[:-1]:
                    dst = dst[k]
                dst[path[-1]] = value
                symbols.validate(bad, ref, timing)
        for field in ("solo_ms", "tail_ms"):
            bad = deepcopy(data)
            row = bad["symbols"][0]
            row[field][2] -= 1
            row["geometry"][0][field][2] -= 1
            with self.assertRaises(ValueError):
                symbols.validate(bad, ref, timing)
        expected = symbols.pins(ref, timing)
        with self.assertRaises(ValueError):
            symbols.symbol_cost(
                self.db, prior.JOB, (expected[0], "0" * 64, *expected[2:])
            )

    def test_standalone(self):
        ref, timing, data = self.read()
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "PRIVATE ?.sqlite"
        target = sqlite3.connect(path)
        self.db.backup(target)
        target.close()
        before = path.read_bytes()
        script = symbols.emit(ref, timing)

        def run(job, source=path):
            return subprocess.run(
                [sys.executable, "-BS", "-", source, str(job)],
                input=script,
                cwd=root,
                env={},
                capture_output=True,
                text=True,
            )

        ok = run(prior.JOB)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertEqual(json.loads(ok.stdout), data)
        self.assertEqual(before, path.read_bytes())
        alias = root / "link"
        alias.symlink_to(path)
        for result in (run(prior.JOB, alias), run(prior.JOB + 1)):
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertNotIn("PRIVATE", result.stderr)
