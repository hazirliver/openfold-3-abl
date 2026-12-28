"""Exercise the emitted reader on a synthetic rank-zero SQLite capture."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from copy import deepcopy
from pathlib import Path

from scripts.openbind.profiling import stack_aux_queue as aq
from scripts.openbind.profiling import test_stack_kernels as toy


def fixture(db):
    toy.fixture(db)
    db.execute("INSERT INTO StringIds VALUES (20,'PRIVATE::attention_kernel')")
    for i in range(1, 6):
        base = i * 1000
        for k, a, b, kind in (
            (100, 361, 363, 1),
            (101, 365, 368, 4),
            (102, 369, 372, 1),
            (103, 372, 374, 1),
            (104, 374, 376, 2),
            (105, 376, 391, 4),
            (106, 391, 393, 1),
        ):
            db.execute(
                f"INSERT INTO {toy.API} VALUES (?,?,?,?,?,0)",
                (base + a, base + b, toy.MAIN, base + k, kind),
            )
        # At wait 2, two partially overlapping kernels cover [376,390).
        # The DtoH copy falls inside this union. A late launch contributes
        # five busy ns to the following bracket but none to either wait.
        for k, a, b, symbol in (
            (100, 364, 369, 11),
            (102, 373, 384, 20),
            (103, 381, 390, 11),
            (106, 398, 405, 12),
        ):
            db.execute(
                f"INSERT INTO {toy.KERNEL} VALUES (?,?,?,0,3,?,NULL,?,1,1,1,32,1,1)",
                (base + a, base + b, toy.PID, base + k, symbol),
            )
        db.execute(
            f"INSERT INTO {aq.sk.KIND}MEMCPY VALUES (?,?,?,0,3,?,4,2)",
            (base + 388, base + 389, toy.PID, base + 104),
        )
    db.commit()


class AuxQueue(unittest.TestCase):
    def setUp(self):
        db = self.db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        fixture(db)
        self.ref = aq.sk.extract(db, toy.JOB)
        rows = [
            dict(
                step=k,
                rank=0,
                threads=2,
                backend="inductor",
                height=123000 + k,
                graphs=1,
                calls=32,
                smoke=False,
            )
            for k in range(201, 245)
        ]
        self.digest = aq.fingerprint(self.ref)
        self.waits = aq.hw.host_waits(db, toy.JOB, self.digest, rows)
        self.gaps = aq.following(self.ref, self.waits)

    def read(self):
        return aq.aux_queue(self.db, toy.JOB, self.digest, self.gaps)

    def test_queue_and_drains(self):
        data = self.read()
        for step, row in zip(aq.sk.STEPS, data["steps"], strict=True):
            self.assertEqual(row["step"], step)
            for k, ns in dict(
                host=35,
                work=33,
                sync_api=18,
                peak_queued=16,
                quarter=1,
                half=13,
                three_quarters=4,
                past_phase=7,
                following_host=10,
                following_gap=5,
            ).items():
                self.assertEqual(row[k + "_ms"], ns / 1e6, k)
            self.assertEqual(
                row["first"],
                dict(
                    ordinal=1,
                    offset_ms=5e-6,
                    duration_ms=3e-6,
                    pending=1,
                    queued_ms=4e-6,
                    drain_ms=3e-6,
                    dtoh_finishes=0,
                    attention_issued=0,
                ),
            )
            for key in ("longest", "post_attention", "max_drain"):
                self.assertEqual(
                    row[key],
                    dict(
                        ordinal=2,
                        offset_ms=16e-6,
                        duration_ms=15e-6,
                        pending=3,
                        queued_ms=14e-6,
                        drain_ms=14e-6,
                        dtoh_finishes=1,
                        attention_issued=1,
                    ),
                )
        summary = data["summary"]
        self.assertEqual(summary["mean_first_cap_ms"], 3e-6)
        self.assertEqual(summary["mean_peak_cap_ms"], 5e-6)
        self.assertEqual(summary["mean_max_drain_cap_ms"], 5e-6)
        self.assertEqual(summary["post_attention_observed"], 5)

    def test_wait_before_attention_and_deferred_return(self):
        row = aq.measure(
            (0, 100, 233, "aux_heads"),
            [(10, 20, 70, "gemm"), (35, 26, 80, "gemm"), (95, 96, 104, "attention")],
            [(15, 27), (36, 44)],
            [(102, 104)],
            (101, 110),
        )
        self.assertEqual(row["longest"]["ordinal"], 1)
        self.assertEqual(row["first"]["pending"], 1)
        self.assertEqual(row["first"]["drain_ms"], 7e-6)
        self.assertEqual(row["max_drain"]["ordinal"], 2)
        self.assertFalse(any(row["post_attention"].values()))
        self.assertEqual(row["peak_queued_ms"], 50e-6)

    def test_nested_driver_does_not_advance_return(self):
        # Runtime exit, not a nested driver exit, determines submission.
        self.db.execute(
            f"CREATE TABLE {aq.sk.KIND}DRIVER AS SELECT start+1 AS start,end-1 AS end,"
            f"globalTid,correlationId,nameId,returnValue FROM {toy.API} "
            "WHERE correlationId=1102"
        )
        self.assertEqual(self.read()["steps"][0]["peak_queued_ms"], 16e-6)

    def test_reject_changed_evidence(self):
        data = self.read()
        for key, value in (
            (("rank",), False),
            (("steps", 0, "calls"), 0),
            (("steps", 0, "host_ms"), float("nan")),
            (("steps", 0, "following_gap_ms"), 0.0),
            (("steps", 0, "peak_queued_ms"), 0.0),
            (("steps", 0, "first", "ordinal"), 2),
            (("steps", 0, "first", "private"), "PRIVATE"),
            (("steps", 1, "post_attention", "attention_issued"), 0),
            (("steps", 3, "longest", "drain_ms"), 1.0),
            (("summary", "mean_first_cap_ms"), 0.0),
        ):
            changed = deepcopy(data)
            item = changed
            for k in key[:-1]:
                item = item[k]
            item[key[-1]] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                aq.validate(changed, self.ref, self.gaps)
        self.db.execute(f"UPDATE {toy.KERNEL} SET end=end+1 WHERE correlationId=1102")
        with self.assertRaises(ValueError):
            self.read()

    def test_gap_bound_changes_per_step(self):
        rows = self.read()["steps"]
        rows[0].update(peak_queued_ms=160, following_gap_ms=1)
        rows[1].update(peak_queued_ms=1, following_gap_ms=160)
        summary = aq.summary(rows)
        self.assertEqual(summary["mean_peak_cap_ms"], 0.400003)
        self.assertEqual(summary["peak_cap_at_least_150ms"], 0)

    def test_standalone_immutable(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "PRIVATE ?.sqlite"
        with closing(sqlite3.connect(path)) as dest:
            self.db.backup(dest)
        before = path.read_bytes()
        reader = aq.emit(self.ref, self.waits)

        def run(job):
            return subprocess.run(
                [sys.executable, "-BS", "-", path, str(job)],
                cwd=root,
                env={},
                input=reader,
                text=True,
                capture_output=True,
            )

        result = run(toy.JOB)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), self.read())
        for token in ("PRIVATE", "cuda", "streamId", "globalTid", "sha256", str(root)):
            self.assertNotIn(token, result.stdout)
        bad = run(toy.JOB + 1)
        self.assertEqual(bad.stdout, "")
        self.assertNotEqual(bad.returncode, 0)
        self.assertEqual(
            bad.stderr.strip(), "Auxiliary queue trace verification failed"
        )
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(list(root.iterdir()), [path])
