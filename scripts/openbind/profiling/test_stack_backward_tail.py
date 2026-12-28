"""Synthetic GPU queues and five guarded EMA intervals. CPU only."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scripts.openbind.profiling import stack_backward_tail as tail
from scripts.openbind.profiling import test_stack_kernels as toy

JOB = 9359
TICK = 20 * tail.MS


class BackwardTail(unittest.TestCase):
    def setUp(self):
        db = self.db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        toy.fixture(db)
        # The fixture has 190 ticks of backward activity including gaps and
        # a device completion 20 ticks beyond the host marker.
        for table in (
            "NVTX_EVENTS",
            toy.API,
            toy.KERNEL,
            toy.sk.KIND + "MEMCPY",
            toy.sk.KIND + "MEMSET",
        ):
            db.execute(f"UPDATE {table} SET start=start*?, end=end*?", (TICK, TICK))
        db.commit()

    def read(self):
        ref = tail.sk.extract(self.db, JOB)
        result = tail.backward_tail(self.db, JOB, tail.fingerprint(ref))
        return ref, result

    def test_partition(self):
        ref, data = self.read()
        self.assertEqual([r["step"] for r in data["steps"]], list(range(233, 238)))
        for row in data["steps"]:
            self.assertEqual(row["host_ms"], 4000)
            self.assertEqual(row["first_after_host_start_ms"], 600)
            self.assertEqual(row["last_minus_host_end_ms"], 400)
            self.assertEqual(row["device_span_ms"], 3800)
            self.assertEqual(sum(s["work_ms"] for s in row["slices"]), 3200)
            self.assertEqual(sum(s["busy_ms"] for s in row["slices"]), 2600)
            self.assertEqual(sum(s["shared_ms"] for s in row["slices"]), 600)
            self.assertEqual(row["slices"][3]["solo_ms"], {"pointwise": 800})
            early = tail.window(row, 1000, False)
            self.assertEqual(early["solo"], {"gemm": 600})
            self.assertEqual(early["shared_ms"], 400)
            self.assertEqual(early["inactive_ms"], 0)
            self.assertEqual(early["transfer_ms"], 0)
            for width, amount in ((250, 250), (500, 500), (1000, 600)):
                late = tail.window(row, width, True)
                self.assertEqual(late["kernel_ms"], amount)
                self.assertEqual(late["inactive_ms"], width - amount)
        text = tail.render(data, ref)
        self.assertIn("GEMM", text)
        self.assertIn("End offset", text)
        self.assertIn("233 | 1000 | 600.00 | 600.00", text)
        self.assertEqual(text.count("### Update "), 5)
        self.assertEqual(text.count("| GEMM | 250.000 | 250.000 |"), 6)
        for token in (
            "PRIVATE",
            "gridX",
            "correlationId",
            "globalTid",
            str(1530 * TICK),
        ):
            self.assertNotIn(token, json.dumps(data) + text)

    def test_copy_ends_before_host_and_loss_overlap(self):
        # The last kernel now ends before the host, followed by a solo copy.
        # An earlier loss kernel overlaps the first 100 ms of backward.
        self.db.execute(
            f"UPDATE {toy.KERNEL} SET end=? WHERE correlationId=1004", (1535 * TICK,)
        )
        self.db.execute(
            f"UPDATE {toy.KERNEL} SET start=?,end=? WHERE correlationId=1007",
            (1655 * TICK, 1665 * TICK),
        )
        self.db.execute(
            f"UPDATE {toy.sk.KIND}MEMCPY SET start=?,end=? WHERE correlationId=1008",
            (1680 * TICK, 1690 * TICK),
        )
        _, data = self.read()
        row = data["steps"][0]
        self.assertEqual(row["last_minus_host_end_ms"], -200)
        self.assertEqual(tail.window(row, 250, False)["kernel_ms"], 150)
        self.assertEqual(tail.window(row, 250, False)["shared_ms"], 100)
        last = tail.window(row, 250, True)
        self.assertEqual(last["transfer_ms"], 200)
        self.assertEqual(last["kernel_ms"], 0)
        self.assertEqual(last["inactive_ms"], 50)
        self.assertEqual(last["solo"], {"DtoH": 200})
        self.assertEqual(data["steps"][1]["last_minus_host_end_ms"], 400)

    def test_corruption(self):
        ref, data = self.read()
        for path, value in (
            (("job",), 9358),
            (("rank",), False),
            (("reference_sha256",), "a" * 64),
            (("steps", 0, "step"), 234),
            (("steps", 0, "host_ms"), 4000.1),
            (("steps", 0, "last_minus_host_end_ms"), -400.0),
            (("steps", 1, "extra"), "private"),
            (("steps", 0, "slices", 0, "span_ms"), 251.0),
            (("steps", 0, "slices", 0, "busy_ms"), 250.0000001),
            (("steps", 0, "slices", 0, "work_ms"), True),
            (("steps", 0, "slices", 2, "shared_ms"), float("nan")),
            (("steps", 2, "slices", 3, "solo_ms"), {"private": 800.0}),
            (("steps", 4, "slices", 3, "solo_ms"), {"gemm": 800.0}),
        ):
            with self.subTest(path=path):
                bad = deepcopy(data)
                target = bad
                for k in path[:-1]:
                    target = target[k]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    tail.validate(bad, ref)
        data["steps"][4]["slices"].pop()
        with self.assertRaises(ValueError):
            tail.validate(data, ref)
        self.db.execute(f"UPDATE {toy.KERNEL} SET end=end+1 WHERE correlationId=5007")
        with self.assertRaises(ValueError):
            tail.backward_tail(self.db, JOB, tail.fingerprint(ref))

    def test_overlapping_windows_or_unordered_segments(self):
        with self.assertRaises(ValueError):
            tail.widths(2000 * tail.MS)
        with self.assertRaises(ValueError):
            tail.partition(
                233,
                (0, 4000 * tail.MS),
                [
                    (0, 2000 * tail.MS, "gemm", 1),
                    (1999 * tail.MS, 3500 * tail.MS, "gemm", 1),
                ],
                dict(host_ms=4000.0, past_phase_ms=0.0),
            )

    def test_standalone(self):
        ref, data = self.read()
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = folder / "PRIVATE ?.sqlite"
        target = sqlite3.connect(path)
        self.db.backup(target)
        target.close()
        before = path.read_bytes()
        script = tail.emit(ref)

        def stream(job, source=path):
            return subprocess.run(
                [sys.executable, "-BS", "-", source, str(job)],
                cwd=folder,
                env={},
                capture_output=True,
                text=True,
                input=script,
            )

        good = stream(JOB)
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertEqual(json.loads(good.stdout), data)
        self.assertEqual(path.read_bytes(), before)
        alias = folder / "link"
        alias.symlink_to(path)
        for bad in (stream(JOB + 1), stream(JOB, alias)):
            self.assertNotEqual(bad.returncode, 0)
            self.assertEqual(bad.stdout, "")
            self.assertEqual(bad.stderr.strip(), "Backward timing verification failed")
