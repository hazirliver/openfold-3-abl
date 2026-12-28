"""Synthetic single-stream fixtures for the sampler landmark reader."""

import sqlite3
import unittest

from scripts.openbind.profiling import sampler_landmarks as reader

ADD = "CUDAFunctor_add<float>"
MUL = "MulFunctor<float>"
NORM = "vectorized_layer_norm_kernel<float>"
STEP = [
    ("gemm", 1),
    ("splitKreduce", 1),
    ("asinh_kernel_cuda", 1),
    ("gemm", 1),
    ("reciprocal_kernel", 1),
    (NORM, 384),
    ("gemm", 1),
    ("gather", 1),
    (ADD, 4),
    (ADD, 64),
    ("gemm", 1),
    ("splitKreduce", 1),
    (ADD, 4),
    ("gather", 1),
    (ADD, 64),
    *[("launch_clamp_scalar", 64), ("gemm", 64)] * 3,
    (ADD, 64),
    (MUL, 256),
    (NORM, 4096),
    (NORM, 384**2),
    ("gather", 1),
    (MUL, 1),
    (ADD, 4),
    (NORM, 4096),
]


class Landmarks(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE StringIds(id,value);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(
              start,end,globalTid,correlationId,nameId,returnValue);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
              start,end,globalPid,streamId,correlationId,demangledName,gridX);
            INSERT INTO StringIds VALUES (-1,'cudaLaunchKernel');
        """)
        for cid, (name, grid) in enumerate(STEP * 20):
            a = 100 + cid * 10
            self.db.execute("INSERT INTO StringIds VALUES (?,?)", (cid, name))
            self.db.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,7,?,-1,0)",
                (a, a + 2, cid),
            )
            self.db.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,3,?,?,?)",
                (a + 3, a + 6, cid, cid, grid),
            )
        self.windows = [(100, 6000, 233, "sample_diffusion")]

    def read(self):
        return reader.extract(self.db, self.windows, tid=7)

    def test_two_launch_projection_in_9359(self):
        def k(name, grid):
            return reader.Kernel(0, 1, 2, 3, name, grid)

        rows = [
            k(ADD, 21824),
            *[k("launch_clamp_scalar", 21824), k("gemm", 15), k("gemm", 5441)] * 3,
            k(ADD, 21824),
            k(MUL, 87296),
        ]
        self.assertTrue(reader._pair_mlp(rows, len(rows), 1396736))
        self.assertFalse(reader._pair_mlp(rows, len(rows), 4096))
        rows[3] = k("gemm", 5440)
        self.assertFalse(reader._pair_mlp(rows, len(rows), 1396736))

    def test_spans_exclude_dynamic_projection_and_norms(self):
        self.db.execute("PRAGMA query_only=ON")
        (record,) = self.read()
        self.assertEqual(record["sampler_kernels"], 20 * 29)
        self.assertEqual(record["sampler_host_ns"], 5900)
        self.assertEqual(
            record["denoise"],
            [
                dict(
                    reps_host_ns=222,
                    static_kernels=20,
                    static_host_ns=184,
                    static_gpu_ns=60,
                    dynamic_kernels=3,
                    dynamic_host_ns=22,
                    dynamic_gpu_ns=9,
                    encoder_norm_gpu_ns=3,
                    decoder_norm_gpu_ns=3,
                )
            ]
            * 20,
        )

    def test_one_kernel_projections(self):
        for table in ("RUNTIME", "KERNEL"):
            self.db.execute(
                f"DELETE FROM CUPTI_ACTIVITY_KIND_{table} WHERE correlationId IN (1,11)"
            )
        first = self.read()[0]["denoise"][0]
        self.assertEqual(first["dynamic_kernels"], 2)
        self.assertEqual(first["static_kernels"], 19)

    def test_reject_wrong_landmarks(self):
        for index in (0, 2, 4, 8, 10, 12, 17, 22, 23, 25, 27, 28):
            with self.subTest(index=index):
                self.db.execute(
                    "UPDATE StringIds SET value='unexpected' WHERE id=?", (index,)
                )
                with self.assertRaises(ValueError):
                    self.read()
                self.db.execute(
                    "UPDATE StringIds SET value=? WHERE id=?", (STEP[index][0], index)
                )

    def test_reject_broken_trace(self):
        table = "CUPTI_ACTIVITY_KIND_KERNEL"
        for change in (
            f"UPDATE {table} SET gridX=4096 WHERE correlationId=24",
            f"UPDATE {table} SET end=end+10 WHERE correlationId=42",
            f"UPDATE {table} SET streamId=9 WHERE correlationId=42",
            f"DELETE FROM {table} WHERE correlationId=42",
            f"INSERT INTO {table} SELECT * FROM {table} WHERE correlationId=42",
            "UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET globalTid=9 WHERE correlationId=42",
        ):
            with self.subTest(change=change):
                self.db.execute("SAVEPOINT before_change")
                self.db.execute(change)
                with self.assertRaises(ValueError):
                    self.read()
                self.db.execute("ROLLBACK TO before_change")
                self.db.execute("RELEASE before_change")

    def test_reject_overlapping_windows(self):
        self.windows.append((5000, 8000, 234, "sample_diffusion"))
        with self.assertRaises(ValueError):
            self.read()


if __name__ == "__main__":
    unittest.main()
