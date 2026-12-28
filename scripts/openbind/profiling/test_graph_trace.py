"""Exercise node-level replay checks using tiny synthetic SQLite traces."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

if __package__:
    from scripts.openbind.profiling import graph_trace as trace
else:
    import graph_trace as trace


def fixture(db):
    db.executescript("""
        CREATE TABLE META_DATA_CAPTURE(name, value);
        INSERT INTO META_DATA_CAPTURE VALUES
            ('PROCESS_0:CUDA_GRAPH_TRACE_OPTIONS:MODE', 'Node'),
            ('PRIVATE', 'PRIVATE');
        CREATE TABLE DIAGNOSTIC_EVENT(severity, text);
        INSERT INTO DIAGNOSTIC_EVENT VALUES(2, 'PRIVATE');
        CREATE TABLE StringIds(id, value);
        INSERT INTO StringIds VALUES (1, 'cudaGraphLaunch_v10000'),
            (2, 'PRIVATE'), (3, 'ncclAllReduce'), (4, 'cuGraphLaunch'),
            (5, 'u233/r0/c0/grad/wait');
        CREATE TABLE NVTX_EVENTS(start, end, globalTid, text, textId);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(
            start, end, globalTid, correlationId, nameId, returnValue
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
            start, end, globalPid, deviceId, contextId, correlationId,
            graphNodeId, demangledName
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(
            start, end, globalPid, deviceId, contextId, correlationId,
            graphNodeId, bytes, copyKind
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(
            start, end, globalPid, deviceId, contextId, correlationId,
            graphNodeId, bytes
        );
    """)
    for step in range(232, 239):
        base = (step - 232) * 10000

        def mark(label, a, b, mode="grad", step=step, base=base):
            db.execute(
                "INSERT INTO NVTX_EVENTS VALUES (?, ?, 16777217, ?, NULL)",
                (base + a, base + b, f"u{step}/r0/c0/{mode}/{label}"),
            )

        mark("ema", 0, 50)
        db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES "
            "(?, ?, 16777216, 0, 1, 900, NULL, 2)",
            (base + 10, base + 50),
        )
        if step in (232, 238):
            continue
        mark("wait", 50, 100)
        mark("run_trunk", 100, 950)
        mark("_rollout", 950, 2930)
        mark("sample_diffusion", 960, 2920, "no_grad")
        mark("_train_diffusion", 3000, 4000)
        mark("backward", 4500, 6500, "backward")
        mark("adam", 6800, 7200)
        for i in range(20):
            offset = 1000 + 100 * i
            mark("_TokenReplay.run", offset, offset + 15, "no_grad")
            cid = (step - 233) * 20 + i + 1
            a = base + offset
            db.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES "
                "(?, ?, 16777217, ?, 1, 0)",
                (a + 3, a + 9, cid),
            )
            # 48 ns of kernels plus one 2 ns copy per call.
            db.executemany(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES "
                "(?, ?, 16777216, 0, 1, ?, ?, 2)",
                [(a + 10 + 2 * j, a + 12 + 2 * j, cid, j + 1) for j in range(24)],
            )
            db.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES "
                "(?, ?, 16777216, 0, 1, ?, 25, 4096, 8)",
                (a + 58, a + 60, cid),
            )
        # Five ns of memset overlap replay. NCCL overlaps the next eager kernel.
        db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES "
            "(?, ?, 16777216, 0, 1, 901, NULL, 512)",
            (base + 1005, base + 1015),
        )
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES "
            "(?, ?, 16777216, 0, 1, 902, NULL, ?)",
            [(base + 6400, base + 6500, 3), (base + 6450, base + 6600, 2)],
        )
    db.execute(
        "UPDATE NVTX_EVENTS SET text=NULL, textId=5 WHERE text='u233/r0/c0/grad/wait'"
    )
    db.commit()


class GraphTraceTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        fixture(self.db)

    def test_intervals(self):
        result = trace.extract(self.db)
        self.assertEqual(result["graph_launches"], 100)
        self.assertEqual(result["nodes_per_launch"], dict(kernel=24, copy=1, memset=0))
        self.assertEqual(result["totals"]["graph_busy_ms"], 0.005)
        self.assertEqual(result["totals"]["wall_ms"], 0.05)
        self.assertEqual(
            [r["step"] for r in result["steps"]], [233, 234, 235, 236, 237]
        )
        for i, row in enumerate(result["steps"]):
            self.assertEqual(row["launches"], 20)
            self.assertEqual(row["offset_ms"], i / 100)
            self.assertEqual(row["wall_ms"], 0.01)
            self.assertEqual(row["graph_busy_ms"], 0.001)
            self.assertEqual(row["graph_only_ms"], 0.000995)
            self.assertEqual(row["nccl_only_ms"], 0.00005)
            self.assertEqual(row["graph_after_rollout_ms"], 0.00003)
            self.assertEqual(row["gpu_busy_ms"], 0.001245)
            self.assertEqual(row["no_recorded_activity_ms"], 0.008755)
            self.assertEqual(row["replay_host_ms"], 0.0003)
            self.assertEqual(row["graph_api_ms"], 0.00012)
            self.assertEqual(row["intersections"], dict(kernel=483, copy=20, memset=1))
            self.assertEqual(
                row["phases"]["post_rollout"],
                dict(wall_ms=0.00007, no_recorded_activity_ms=0.00004),
            )
        self.assertNotIn("PRIVATE", json.dumps(result))

    def test_runtime_driver_aliases(self):
        expected = trace.extract(self.db)
        self.db.execute("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER AS
            SELECT start+1 AS start, end-1 AS end, globalTid,
                correlationId+100 AS correlationId, 4 AS nameId, returnValue
            FROM CUPTI_ACTIVITY_KIND_RUNTIME
        """)
        self.db.execute(
            "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET correlationId=correlationId+100 "
            "WHERE graphNodeId>0"
        )
        self.assertEqual(trace.extract(self.db), expected)
        self.db.execute(
            "UPDATE CUPTI_ACTIVITY_KIND_DRIVER SET end=end+4 WHERE correlationId=101"
        )
        with self.assertRaises(ValueError):
            trace.extract(self.db)

    def test_clip_eager_work_at_boundary(self):
        self.db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL "
            "VALUES(19990,20015,16777216,0,1,999,NULL,2)"
        )
        steps = trace.extract(self.db)["steps"]
        self.assertEqual(steps[0]["gpu_busy_ms"], 0.001255)
        self.assertEqual(steps[1]["gpu_busy_ms"], 0.001255)
        self.assertEqual(steps[2]["gpu_busy_ms"], 0.001245)

    def test_fail_closed(self):
        kernel = "CUPTI_ACTIVITY_KIND_KERNEL"
        runtime = "CUPTI_ACTIVITY_KIND_RUNTIME"
        for change in (
            "DELETE FROM META_DATA_CAPTURE",
            "UPDATE META_DATA_CAPTURE SET value='Graph'",
            "INSERT INTO DIAGNOSTIC_EVENT VALUES (3, 'PRIVATE')",
            "INSERT INTO DIAGNOSTIC_EVENT VALUES (2, 'Dropped events')",
            "DELETE FROM NVTX_EVENTS WHERE start=60000",
            "UPDATE NVTX_EVENTS SET globalTid=16777218 WHERE start=10000",
            "UPDATE NVTX_EVENTS SET text='u234/r1/c0/grad/ema' WHERE start=20000",
            "INSERT INTO NVTX_EVENTS SELECT * FROM NVTX_EVENTS WHERE start=10000",
            "UPDATE NVTX_EVENTS SET end=11101 WHERE start=11000",
            "DELETE FROM NVTX_EVENTS WHERE start=11000",
            "UPDATE NVTX_EVENTS SET end=11005 WHERE start=11000",
            f"DELETE FROM {runtime} WHERE correlationId=1",
            f"UPDATE {runtime} SET returnValue=1 WHERE correlationId=1",
            f"UPDATE {runtime} SET correlationId=2 WHERE correlationId=1",
            f"UPDATE {runtime} SET globalTid=16777218 WHERE correlationId=1",
            f"INSERT INTO {runtime} SELECT * FROM {runtime} WHERE correlationId=1",
            f"DELETE FROM {kernel} WHERE start>=60000",
            f"DELETE FROM {kernel} WHERE start<10000",
            f"DELETE FROM {kernel} WHERE start=16450",
            f"UPDATE {kernel} SET end=20001 WHERE correlationId=3",
            f"UPDATE {kernel} SET start=11000 WHERE correlationId=1",
            f"UPDATE {kernel} SET graphNodeId=NULL WHERE correlationId=1",
            f"UPDATE {kernel} SET correlationId=999 WHERE correlationId=2",
            f"UPDATE {kernel} SET demangledName=3 WHERE correlationId=1",
            f"UPDATE {kernel} SET deviceId=1 WHERE correlationId=1",
            f"UPDATE {kernel} SET globalPid=0 WHERE correlationId=1",
            f"DELETE FROM {kernel} WHERE graphNodeId>10",
            f"DELETE FROM {kernel} WHERE graphNodeId=1 AND correlationId=99",
            f"INSERT INTO {kernel} SELECT * FROM {kernel} WHERE correlationId=1",
            "DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE correlationId=49",
            "DELETE FROM CUPTI_ACTIVITY_KIND_MEMSET",
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.db.execute(change)
                trace.extract(self.db)
            self.db.rollback()
        with self.assertRaises(ValueError):
            trace.extract(self.db, rank=1)

    def test_stdin_immutable(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "PRIVATE ?.sqlite"
            with closing(sqlite3.connect(path)) as db:
                self.db.backup(db)
            original = path.read_bytes()

            def run():
                return subprocess.run(
                    [sys.executable, "-B", "-S", "-", str(path)],
                    cwd=folder,
                    env={"PYTHONPATH": str(Path(trace.__file__).resolve().parents[3])},
                    input=Path(trace.__file__).read_bytes(),
                    capture_output=True,
                    check=False,
                )

            result = run()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), trace.extract(self.db))
            self.assertEqual(original, path.read_bytes())
            with closing(sqlite3.connect(path)) as db:
                db.execute("DELETE FROM META_DATA_CAPTURE")
                db.commit()
            result = run()
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)
            self.assertNotIn(b"PRIVATE", result.stderr)
            self.assertNotIn(folder.encode(), result.stderr)


if __name__ == "__main__":
    unittest.main()
