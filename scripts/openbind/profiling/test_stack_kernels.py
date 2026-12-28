"""Tiny rank-zero traces with exact asynchronous and cross-thread timings."""

import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

if __package__:
    from scripts.openbind.profiling import phase_clock
    from scripts.openbind.profiling import stack_kernels as sk
else:
    import phase_clock
    import stack_kernels as sk

KERNEL = sk.KIND + "KERNEL"
API = sk.KIND + "RUNTIME"
PID = 1 << 24
MAIN = PID + 1
WORKER = PID + 2
JOB = 95001


def fixture(db):
    db.executescript("""
        CREATE TABLE DIAGNOSTIC_EVENT(severity,text);
        INSERT INTO DIAGNOSTIC_EVENT VALUES (2,'PRIVATE');
        CREATE TABLE NVTX_EVENTS(start,end,globalTid,text,textId);
        CREATE TABLE StringIds(id,value);
        INSERT INTO StringIds VALUES
            (1,'cudaLaunchKernel_v7000'),(2,'cudaMemcpyAsync_v3020'),
            (3,'cudaMemsetAsync_v3020'),(4,'cudaStreamSynchronize_v3020'),
            (5,'cudaGraphLaunch'), (6,'cuLaunchKernel'),
            (7,'u233/r0/c-1/grad/wait'),
            (11,'PRIVATE::nvjet_tst_128x160'),
            (12,'PRIVATE::elementwise_kernel'),
            (13,'PRIVATE::ncclDevKernel_AllReduce');
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(
            start,end,globalTid,correlationId,nameId,returnValue);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
            start,end,globalPid,deviceId,contextId,correlationId,graphNodeId,
            demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(
            start,end,globalPid,deviceId,contextId,correlationId,bytes,copyKind);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(
            start,end,globalPid,deviceId,contextId,correlationId,bytes);
    """)
    for step in range(232, 239):
        base = (step - 232) * 1000

        def mark(name, start, end, mode="grad", step=step, base=base):
            db.execute(
                "INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,NULL)",
                (base + start, base + end, MAIN, f"u{step}/r0/c-1/{mode}/{name}"),
            )

        def launch(i, at, a, b, sid, tid=MAIN, grid=64, base=base):
            db.execute(
                f"INSERT INTO {API} VALUES (?,?,?,?,1,0)",
                (base + at, base + at + 2, tid, base + i),
            )
            db.execute(
                f"INSERT INTO {KERNEL} VALUES (?,?,?,0,3,?,NULL,?,?,1,1,128,1,1)",
                (base + a, base + b, PID, base + i, sid, grid),
            )

        mark("ema", 0, 25)
        launch(1, 4, 10, 20, 11)
        if step in (232, 238):
            continue
        mark("wait", 25, 50)
        mark("transfer", 55, 100)
        mark("run_trunk", 100, 300)
        for j in range((1, 4, 2, 3, 3)[step - 233]):
            t = 110 + 45 * j
            mark("template", t, t + 10)
            mark("msa_module", t + 10, t + 20)
            mark("pairformer_stack", t + 20, t + 44)
            launch(2 if not j else 20 + j, t + 25, t + 30, t + 40, 12)
        mark("_rollout", 300, 400)
        mark("sample_diffusion", 320, 350, "no_grad")
        mark("aux_heads", 360, 395)
        mark("_train_diffusion", 410, 450)
        mark("loss", 450, 500)
        mark("backward", 500, 700, "backward")
        # 20 ns of loss lands in backward. Worker kernels overlap for 20 ns.
        # The copy overlaps one of them for another 10 ns. A final kernel
        # starts in backward and continues for 20 ns into the next phase.
        launch(4, 480, 490, 520, 11)
        launch(5, 521, 530, 590, 11, WORKER)
        launch(6, 528, 570, 630, 12, WORKER)
        launch(7, 650, 690, 720, 11, MAIN, 128)
        for i, at, kind in [(8, 550, 2), (9, 635, 4), (10, 725, 3), (11, 750, 3)]:
            db.execute(
                f"INSERT INTO {API} VALUES (?,?,?,?,?,0)",
                (base + at, base + at + 3, MAIN, base + i, kind),
            )
        db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,0,3,?,4,2)",
            (base + 560, base + 570, PID, base + 8),
        )
        db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (?,?,?,0,3,?,128)",
            (base + 730, base + 745, PID, base + 10),
        )
        mark("clip_and_accumulate", 700, 770)
        mark("_sync_and_average_grads", 770, 850, "no_grad")
        launch(12, 780, 800, 840, 13)
        mark("adam", 850, 900)
        mark("reset_accumulator", 920, 970)
    db.execute("UPDATE NVTX_EVENTS SET text=NULL,textId=7 WHERE start=1025")
    db.commit()


class StackKernelTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        fixture(self.db)

    def test_families_require_recognized_launch_shapes(self):
        for raw, geometry in sk.NORM_768.items():
            self.assertEqual(sk.symbol(raw, geometry)[0], "layer_norm")
            self.assertEqual(sk.symbol(raw, (1,) * 6)[0], "other")
        self.assertEqual(sk.symbol("cudnn_sm80_fprop_sdpa", (1,) * 6)[0], "attention")
        self.assertEqual(
            sk.symbol("trimul_bwd_kernel", (1,) * 6)[0], "triangle_multiplication"
        )
        for digest, geometries in sk.ATTENTION_768.items():
            with patch.object(sk.hashlib, "sha256") as h:
                h.return_value.hexdigest.return_value = digest + "0" * 48
                for shape in geometries:
                    self.assertEqual(sk.symbol("PRIVATE", shape), ("attention", digest))
                self.assertEqual(sk.symbol("PRIVATE", (1,) * 6)[0], "other")

    def test_partition_and_issuance(self):
        self.assertEqual(sk.LABELS, phase_clock.LABELS)
        r = sk.extract(self.db, JOB)
        self.assertEqual(r["job"], JOB)
        self.assertEqual(r["rank"], 0)
        self.assertEqual([s["cycles"] for s in r["steps"]], [1, 4, 2, 3, 3])
        self.assertEqual(r["coverage"]["unmatched_memset_apis"], 5)
        self.assertEqual(r["totals"]["host_ms"], 0.005)
        self.assertEqual(r["totals"]["calls"], 53)
        self.assertEqual(r["totals"]["kernels"], 43)
        self.assertEqual(r["phases"]["pairformer_stack"]["kernels"], 13)
        self.assertEqual(r["phases"]["run_trunk"]["kernels"], 0)
        self.assertEqual(r["phases"]["wait"]["gap_ms"], 0.000125)
        for s in r["steps"]:
            b = s["backward"]
            self.assertEqual(b["kernels"], 3)
            self.assertEqual(b["calls"], 4)
            self.assertEqual(b["off_thread_calls"], 2)
            expected = dict(
                host=200,
                busy=130,
                gap=70,
                max_gap=60,
                overlap=30,
                work=160,
                past_phase=20,
                off_thread_work=120,
                solo=100,
                sync_api=3,
                kernel_api=6,
            )
            for k, n in expected.items():
                self.assertEqual(b[k + "_ms"], n / 1e6, k)
            self.assertEqual(b["gaps"], 2)
        b = r["phases"]["backward"]
        self.assertEqual(b["families"]["DtoH"]["bytes"], 20)
        self.assertEqual(b["families"]["gemm"]["calls"], 10)
        self.assertEqual(b["families"]["gemm"]["work_ms"], 0.00045)
        self.assertEqual(b["families"]["gemm"]["solo_ms"], 0.0003)
        gemm = b["top"][0]
        sha = hashlib.sha256(b"PRIVATE::nvjet_tst_128x160").hexdigest()[:16]
        self.assertEqual(gemm["symbol"], sha)
        self.assertEqual(gemm["shapes"], 2)
        self.assertEqual(gemm["geometry"][0]["grid"], [64, 1, 1])
        self.assertEqual(gemm["geometry"][0]["block"], [128, 1, 1])
        self.assertNotIn("PRIVATE", json.dumps(r))
        for k in ("host_ms", "work_ms", "solo_ms", "busy_ms", "gap_ms", "overlap_ms"):
            self.assertAlmostEqual(
                r["totals"][k], sum(v[k] for v in r["phases"].values())
            )
        for v in r["phases"].values():
            self.assertAlmostEqual(v["busy_ms"] + v["gap_ms"], v["host_ms"])
            for k in ("calls", "work_ms", "solo_ms"):
                self.assertAlmostEqual(
                    v[k], sum(row[k] for row in v["families"].values())
                )

    def test_crossing_windows(self):
        before = sk.extract(self.db, JOB)
        for i, t in enumerate((990, 1990, 5990)):
            self.db.execute(
                f"INSERT INTO {API} VALUES (?,?,?,?,1,0)",
                (t - 5, t - 4, MAIN, 9500 + i),
            )
            self.db.execute(
                f"INSERT INTO {KERNEL} VALUES (?,?,?,0,3,?,NULL,11,2,1,1,4,1,1)",
                (t, t + 15, PID, 9500 + i),
            )
        after = sk.extract(self.db, JOB)
        self.assertEqual(after["coverage"]["from_leading_guard"], 1)
        for k, n in (("work_ms", 30), ("busy_ms", 30), ("solo_ms", 25)):
            self.assertAlmostEqual(after["totals"][k] - before["totals"][k], n / 1e6)
        for i, n in enumerate((15, 5, 0, 0, 10)):
            self.assertAlmostEqual(
                after["steps"][i]["totals"]["busy_ms"]
                - before["steps"][i]["totals"]["busy_ms"],
                n / 1e6,
            )

    def test_driver_alias(self):
        expected = sk.extract(self.db, JOB)
        self.db.execute(
            f"CREATE TABLE {sk.KIND}DRIVER AS SELECT * FROM {API} "
            "WHERE correlationId=1005"
        )
        self.assertEqual(sk.extract(self.db, JOB), expected)
        self.db.execute(f"DELETE FROM {API} WHERE correlationId=1005")
        r = sk.extract(self.db, JOB)
        self.assertEqual(r["coverage"]["driver"], 1)
        self.assertEqual(r["phases"], expected["phases"])

    def test_guards_require_successful_ema_launches(self):
        for query in (
            f"DELETE FROM {API} WHERE correlationId=1",
            f"DELETE FROM {API} WHERE correlationId=6001",
            f"UPDATE {API} SET returnValue=1 WHERE correlationId=6001",
            f"UPDATE {API} SET start=-3,end=-1 WHERE correlationId=1",
        ):
            with (
                self.subTest(query=query),
                self.assertRaisesRegex(sk.Incomplete, "Missing guard"),
            ):
                self.db.execute(query)
                sk.extract(self.db, JOB)
            self.db.rollback()

    def test_deferred_kernel_is_work_but_cannot_guard_capture(self):
        # Queue the final collective past the start of EMA 238. Earlier
        # measured work must remain counted, even after a real guard kernel.
        before = sk.extract(self.db, JOB)
        self.db.execute(
            f"UPDATE {KERNEL} SET start=6040,end=6080 WHERE correlationId=5012"
        )
        delayed = sk.extract(self.db, JOB)
        self.assertEqual(before["coverage"], delayed["coverage"])
        self.assertEqual(before["totals"]["work_ms"], delayed["totals"]["work_ms"])
        self.assertAlmostEqual(
            before["totals"]["busy_ms"] - delayed["totals"]["busy_ms"], 40 / 1e6
        )
        self.db.execute(f"DELETE FROM {KERNEL} WHERE correlationId=6001")
        with self.assertRaisesRegex(sk.Incomplete, "Missing guard"):
            sk.extract(self.db, JOB)

    def test_each_step_needs_device_copies_fills_and_collectives(self):
        for table, cid in (("MEMCPY", 3008), ("MEMSET", 3010)):
            with self.subTest(table=table):
                self.db.execute("BEGIN")
                self.db.execute(f"DROP TABLE {sk.KIND}{table}")
                with self.assertRaisesRegex(sk.Incomplete, "Missing trace tables"):
                    sk.extract(self.db, JOB)
                self.db.rollback()
                for action in ("DELETE FROM {} ", "UPDATE {} SET bytes=0 "):
                    self.db.execute(
                        action.format(sk.KIND + table) + "WHERE correlationId=?", (cid,)
                    )
                    with self.assertRaisesRegex(sk.Incomplete, "Missing transfer"):
                        sk.extract(self.db, JOB)
                    self.db.rollback()
        # Keep a valid launch and kernel in sync, but move NCCL to backward.
        self.db.execute(
            f"UPDATE {KERNEL} SET demangledName=11 WHERE correlationId=3012"
        )
        self.db.execute(
            f"UPDATE {KERNEL} SET demangledName=13 WHERE correlationId=3005"
        )
        with self.assertRaisesRegex(sk.Incomplete, "Missing transfer"):
            sk.extract(self.db, JOB)

    def test_reject_incomplete(self):
        for change in (
            "DELETE FROM NVTX_EVENTS WHERE start IN (0,6000)",
            "DELETE FROM NVTX_EVENTS WHERE start=1500",
            "DELETE FROM NVTX_EVENTS WHERE start=2110",
            "DELETE FROM NVTX_EVENTS WHERE start BETWEEN 2110 AND 2130",
            "UPDATE NVTX_EVENTS SET end=1111 WHERE start=1100",
            "UPDATE NVTX_EVENTS SET text='u233/r1/c-1/grad/ema' WHERE start=1000",
            "UPDATE NVTX_EVENTS SET text='u233/r0/c-1/grad/backward' WHERE start=1500",
            "UPDATE NVTX_EVENTS SET text='u233/r0/c0/grad/ema' WHERE start=1000",
            "UPDATE NVTX_EVENTS SET globalTid=0 WHERE start=1000",
            "INSERT INTO NVTX_EVENTS SELECT * FROM NVTX_EVENTS WHERE start=1450",
            "INSERT INTO DIAGNOSTIC_EVENT VALUES (3,'PRIVATE')",
            "INSERT INTO DIAGNOSTIC_EVENT VALUES (2,'Dropped events')",
            f"UPDATE {KERNEL} SET deviceId=1 WHERE correlationId=1002",
            f"UPDATE {KERNEL} SET globalPid=3 WHERE correlationId=1002",
            f"UPDATE {KERNEL} SET graphNodeId=7 WHERE correlationId=1002",
            f"UPDATE {KERNEL} SET blockY=0 WHERE correlationId=1002",
            f"UPDATE {KERNEL} SET start=end WHERE correlationId=1002",
            f"UPDATE {KERNEL} SET demangledName=999 WHERE correlationId=1002",
            f"DELETE FROM {KERNEL} WHERE start>=6000",
            f"DELETE FROM {KERNEL} WHERE start<1000",
            f"DELETE FROM {KERNEL} WHERE correlationId=1005",
            f"INSERT INTO {KERNEL} SELECT * FROM {KERNEL} WHERE correlationId=1005",
            f"DELETE FROM {API} WHERE correlationId=1005",
            f"UPDATE {API} SET returnValue=1 WHERE correlationId=1005",
            f"UPDATE {API} SET nameId=5 WHERE correlationId=1005",
            f"UPDATE {API} SET globalTid=0 WHERE correlationId=1005",
            f"UPDATE {API} SET correlationId=1002 WHERE correlationId=1005",
            f"INSERT INTO {API} SELECT * FROM {API} WHERE correlationId=1005",
        ):
            with self.subTest(change=change), self.assertRaises(sk.Incomplete):
                self.db.execute(change)
                sk.extract(self.db, JOB)
            self.db.rollback()
        for job in (0, False, "999"):
            with self.assertRaises(sk.Incomplete):
                sk.extract(self.db, job)

    def test_stdin_read_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "PRIVATE ?.sqlite"
            with closing(sqlite3.connect(path)) as disk:
                self.db.backup(disk)
            original = path.read_bytes()

            def run():
                return subprocess.run(
                    [sys.executable, "-B", "-S", "-", str(path), str(JOB)],
                    cwd=folder,
                    env={},
                    input=Path(sk.__file__).read_bytes(),
                    capture_output=True,
                    check=False,
                )

            result = run()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), sk.extract(self.db, JOB))
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(folder).iterdir()), [path])
            with closing(sqlite3.connect(path)) as disk:
                disk.execute("DELETE FROM NVTX_EVENTS")
                disk.commit()
            result = run()
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)
            self.assertNotIn(b"PRIVATE", result.stderr)
            self.assertNotIn(folder.encode(), result.stderr)


if __name__ == "__main__":
    unittest.main()
