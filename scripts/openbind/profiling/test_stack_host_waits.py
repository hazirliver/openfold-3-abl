"""Read-only synthetic CUDA/NVTX traces. No device, cluster or input data."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scripts.openbind.profiling import stack_host_waits as hw
from scripts.openbind.profiling import test_stack_kernels as toy

EDGE = "reset_accumulator -> ema"
MEMCPY = hw.sk.KIND + "MEMCPY"


class HostWaits(unittest.TestCase):
    def setUp(self):
        db = self.db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        toy.fixture(db)
        self.rows = [
            dict(
                rank=0,
                step=step,
                calls=32,
                graphs=1,
                backend="inductor",
                threads=2,
                smoke=False,
                height=987654 + (step - 233) * 1000,
            )
            for step in range(201, 245)
        ]
        db.execute("INSERT INTO StringIds VALUES (14,'PRIVATE::scatter_kernel')")
        # Give one empty bracket a slope of -1 ns per 1000 height units.
        db.execute("UPDATE NVTX_EVENTS SET end=end+start/1000 WHERE text LIKE '%/adam'")
        for i, size in enumerate((1, 2, 4, 8, 24), 1):
            base = i * 1000
            for a, b, offset, kind in (
                (971, 974, 100, 2),
                (974, 980, 101, 4),
                (984, 986, 102, 1),
                (992, 995, 103, 2),
            ):
                db.execute(
                    f"INSERT INTO {toy.API} VALUES (?,?,?,?,?,0)",
                    (base + a, base + b, toy.MAIN, base + offset, kind),
                )
            db.execute(
                f"INSERT INTO {MEMCPY} VALUES (?,?,?,0,3,?,?,2)",
                (base + 975, base + 978, toy.PID, base + 100, size),
            )
            db.execute(
                f"INSERT INTO {toy.KERNEL} VALUES (?,?,?,0,3,?,NULL,14,1,1,1,32,1,1)",
                (base + 986, base + 990, toy.PID, base + 102),
            )
            db.execute(
                f"INSERT INTO {MEMCPY} VALUES (?,?,?,0,3,?,256,1)",
                (base + 997, base + 999, toy.PID, base + 103),
            )
        db.commit()

    def read(self):
        ref = hw.sk.extract(self.db, toy.JOB)
        return ref, hw.host_waits(self.db, toy.JOB, hw.fingerprint(ref), self.rows)

    def test_gap_partition_and_private_fit(self):
        ref, data = self.read()
        self.assertEqual(data["reference_sha256"], hw.fingerprint(ref))
        w = data["windows"][EDGE]
        values = w["series"]
        for k, t in dict(
            host=30,
            busy=9,
            gap=21,
            max_gap=8,
            max_between=4,
            gap_dtoh_copy=3,
            gap_dtoh_sync=3,
            gap_between_after_dtoh=4,
            gap_between_other=6,
            gap_other_sync=0,
            gap_other_submit=5,
            sync_api=6,
            dtoh_sync_api=6,
        ).items():
            self.assertEqual(values[k + "_ms"], [t / 1e6] * 5, k)
        for k in ("DtoH", "HtoD", "index", "kernels", "sync_calls", "dtoh_sync_calls"):
            self.assertEqual(values[k], [1] * 5)
        self.assertEqual(set(w["dtoh_sizes"]), set(hw.SIZES[:5]))
        for size in w["dtoh_sizes"].values():
            self.assertEqual(size["completion_in_sync"], 1)
            self.assertEqual(size["work_ms"], 3 / 1e6)
        self.assertEqual(w["height_fit"], {"host": None, "gap": None})
        fit = data["windows"]["adam -> reset_accumulator"]["height_fit"]["host"]
        self.assertEqual(fit["r"], -1)
        self.assertEqual(fit["ms_per_1000"], -1e-6)
        for token in (
            "PRIVATE",
            "987654",
            "globalTid",
            "streamId",
            "correlationId",
            "cudaMemcpy",
        ):
            self.assertNotIn(token, json.dumps(data))

    def test_nested_driver_and_other_thread(self):
        db = self.db
        db.execute(
            f"CREATE TABLE {hw.sk.KIND}DRIVER AS SELECT start+1 AS start,"
            "end-1 AS end, globalTid,correlationId,nameId,returnValue "
            f"FROM {toy.API} WHERE correlationId=1100"
        )
        db.execute(
            f"UPDATE {toy.API} SET globalTid=? WHERE correlationId=2101", (toy.WORKER,)
        )
        # DtoH finished before the third adjacent sync.
        db.execute(f"UPDATE {toy.API} SET start=3979 WHERE correlationId=3101")
        # Distinct sync on another thread overlaps the fourth copy and sync.
        db.execute(
            f"INSERT INTO {toy.API} VALUES (4972,4982,?,88888,4,0)", (toy.WORKER,)
        )
        _, data = self.read()
        window = data["windows"][EDGE]
        self.assertEqual(window["series"]["dtoh_sync_calls"], [1, 0, 1, 1, 1])
        self.assertEqual(window["dtoh_sizes"]["1B"]["calls"], 1)
        self.assertEqual(window["dtoh_sizes"]["4B"]["completion_in_sync"], 0)
        self.assertEqual(window["series"]["sync_api_ms"][3], 16 / 1e6)
        self.assertEqual(window["series"]["gap_dtoh_sync_ms"][3], 3 / 1e6)
        self.assertEqual(window["series"]["gap_other_sync_ms"][3], 4 / 1e6)

    def test_clipped_intervals_and_intervening_submit(self):
        # A launch in Adam causes device work in the next unmarked gap.
        self.db.execute(
            f"INSERT INTO {toy.API} VALUES (1899,1903,?,33333,1,0)", (toy.MAIN,)
        )
        self.db.execute(
            f"INSERT INTO {toy.KERNEL} VALUES "
            "(1905,1909,?,0,3,33333,NULL,14,1,1,1,32,1,1)",
            (toy.PID,),
        )
        self.db.execute(f"UPDATE {toy.API} SET start=2976 WHERE correlationId=2101")
        self.db.execute(
            f"INSERT INTO {toy.API} VALUES (2974,2975,?,44444,3,0)", (toy.MAIN,)
        )
        _, data = self.read()
        window = data["windows"]["adam -> reset_accumulator"]["series"]
        self.assertEqual(window["calls"], [0] * 5)
        self.assertEqual(window["busy_ms"][0], 4 / 1e6)
        self.assertEqual(window["gap_other_submit_ms"][0], 2 / 1e6)
        self.assertEqual(data["windows"][EDGE]["series"]["dtoh_sync_calls"][1], 0)

    def test_bad_report_and_inputs(self):
        ref, data = self.read()
        for path, value in (
            (("reference_sha256",), "a" * 64),
            (("windows", EDGE, "series", "DtoH", 1), True),
            (("windows", EDGE, "series", "gap_other_submit_ms", 0), 0.0),
            (("windows", EDGE, "series", "host_ms", 0), 0.1),
            (("windows", EDGE, "series", "sync_calls", 0), 2),
            (("windows", EDGE, "dtoh_sizes", "1B", "bytes"), 2),
            (("windows", EDGE, "dtoh_sizes", "8B", "completion_in_sync"), 2),
            (("windows", EDGE, "dtoh_sizes", "PRIVATE"), {}),
            (("windows", EDGE, "height_fit", "gap"), {}),
            (("windows", "adam -> reset_accumulator", "height_fit", "host", "r"), 1.5),
            (("windows", EDGE, "extra"), "PRIVATE"),
        ):
            bad = deepcopy(data)
            row = bad
            for key in path[:-1]:
                row = row[key]
            row[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                hw.validate(bad, ref)
        for chunks in (self.rows[1:], [self.rows[0] | dict(calls=31), *self.rows[1:]]):
            with self.assertRaises(ValueError):
                hw.host_waits(self.db, toy.JOB, hw.fingerprint(ref), chunks)
        self.db.execute(f"UPDATE {MEMCPY} SET bytes=4321 WHERE correlationId=1100")
        with self.assertRaises(ValueError):
            hw.host_waits(self.db, toy.JOB, hw.fingerprint(ref), self.rows)

    def test_standalone_read_only(self):
        ref, data = self.read()
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        db = root / "PRIVATE ?.sqlite"
        chunks = root / "PRIVATE.json"
        chunks.write_text(json.dumps(self.rows))
        target = sqlite3.connect(db)
        self.db.backup(target)
        target.close()
        before = db.read_bytes()
        code = hw.emit(ref)

        def run(job):
            return subprocess.run(
                [sys.executable, "-B", "-S", "-", db, str(job), chunks],
                cwd=root,
                env={},
                text=True,
                input=code,
                capture_output=True,
            )

        out = run(toy.JOB)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout), data)
        self.assertEqual(db.read_bytes(), before)
        self.assertNotEqual(run(toy.JOB + 1).returncode, 0)
        chunks.write_text(chunks.read_text().replace('"rank":', '"rank":0,"rank":', 1))
        invalid = run(toy.JOB)
        self.assertFalse(invalid.stdout)
        self.assertEqual(invalid.stderr.strip(), "Host wait trace verification failed")


if __name__ == "__main__":
    unittest.main()
