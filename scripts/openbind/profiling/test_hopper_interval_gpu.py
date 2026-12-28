"""Synthetic post-rollout windows. No GPU or private captures required."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

if __package__:
    from scripts.openbind.profiling import hopper_interval_gpu as gpu
else:
    import hopper_interval_gpu as gpu


def fixture(db):
    db.executescript("""
        CREATE TABLE StringIds(id, value);
        INSERT INTO StringIds VALUES (1,'u233/r8/c-1/grad/ema'),
            (2,'cudaStreamSynchronize_v3020'), (3,'sensitive_symbol'),
            (4,'cuEventSynchronize');
        CREATE TABLE NVTX_EVENTS(start, end, globalTid, text, textId);
        INSERT INTO NVTX_EVENTS VALUES (0,1,16777218,NULL,1),
            (3,10,16777218,'u233/r8/c1/grad/_rollout',NULL),
            (30,34,16777218,'u233/r8/c1/grad/_train_diffusion',NULL),
            (37,38,16777218,'u234/r8/c-1/grad/ema',NULL),
            (40,50,16777218,'u234/r8/c2/grad/_rollout',NULL),
            (60,66,16777218,'u234/r8/c2/grad/_train_diffusion',NULL),
            (70,71,16777218,'u235/r8/c-1/grad/ema',NULL);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,globalPid,deviceId);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
            (1,10,16777216,0), (7,14,16777216,0), (12,17,16777216,0),
            (30,31,16777216,0), (10,60,33554432,1);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(
            start,end,globalPid,deviceId,copyKind,bytes);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
            (8,11,16777216,0,2,80), (17,18,16777216,0,2,4),
            (24,25,16777216,0,1,128);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start,end,globalPid,deviceId);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (28,32,16777216,0);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,nameId);
        INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
            (2,15,16777218,2), (18,26,16777218,3), (14,30,33554432,2);
        CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER(start,end,globalTid,nameId);
        INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER VALUES (13,20,16777220,4);
    """)


class IntervalGPUTest(unittest.TestCase):
    def test_union_clipping_thread_scope_and_empty_step(self):
        with closing(sqlite3.connect(":memory:")) as db:
            fixture(db)
            result = gpu.extract(db, 8, 233, 234)
        first, second = result["steps"]
        self.assertEqual(
            first,
            dict(
                step=233,
                interval_ns=20,
                gpu_busy_ns=11,
                no_recorded_activity_ns=9,
                kernel_count=2,
                dtoh_count=2,
                dtoh_le_8_bytes_count=1,
                dtoh_bytes_started=4,
                dtoh_ns=2,
                sync_count=2,
                sync_ns=10,
                sync_gpu_overlap_ns=8,
            ),
        )
        self.assertEqual(second["gpu_busy_ns"], 0)
        self.assertEqual(second["no_recorded_activity_ns"], 10)

    def test_incomplete_or_ambiguous(self):
        with closing(sqlite3.connect(":memory:")) as db:
            fixture(db)
            for args in [(0, 233, 234), (8, 233, 235), (8, 234, 233)]:
                with self.assertRaises(ValueError):
                    gpu.extract(db, *args)
            for change in (
                "UPDATE NVTX_EVENTS SET end=32 WHERE end=10",
                "UPDATE NVTX_EVENTS SET globalTid=16777219 WHERE end=10",
                "INSERT INTO NVTX_EVENTS SELECT * FROM NVTX_EVENTS WHERE end=10",
                "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET deviceId=1 WHERE end=14",
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    db.execute(change)
                    gpu.extract(db, 8, 233, 234)
                db.rollback()

    def test_cli_numeric_only_and_no_writes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sensitive name?.sqlite"
            with closing(sqlite3.connect(path)) as db:
                fixture(db)
            original = path.read_bytes()
            cmd = [sys.executable, "-B", gpu.__file__, "--last", "234"]
            pair = ["--trace", "8", str(path)]
            runs = json.loads(subprocess.check_output(cmd + pair + pair))["traces"]
            self.assertEqual(len(runs), 2)
            self.assertEqual(runs[0], runs[1])
            self.assertEqual(runs[0]["rank"], 8)
            for row in runs[0]["steps"]:
                self.assertTrue(all(type(v) is int for v in row.values()))
            self.assertEqual(path.read_bytes(), original)
            error = subprocess.run(
                cmd + ["--trace", "8", str(path) + ".missing"], capture_output=True
            )
            self.assertNotEqual(error.returncode, 0)
            self.assertFalse(error.stdout)
            self.assertNotIn(b"sensitive", error.stderr)
            self.assertEqual(list(path.parent.iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
