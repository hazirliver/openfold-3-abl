"""Synthetic fixtures exercise time, attribution and partial-export handling offline."""

import json
import random
import sqlite3
import unittest
from contextlib import closing
from xml.etree import ElementTree

from scripts.openbind.profiling.nsys_extract import (
    NS_PER_MS,
    Ranges,
    Window,
    duration,
    extract,
    intersection,
    union,
)
from scripts.openbind.profiling.nsys_report import render


def fixture():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE StringIds(id, value);
        INSERT INTO StringIds VALUES
          (1,'u236/r0/c-1/no_grad/ema'), (2,'cudaLaunchKernel_v7000'),
          (3,'ncclAllReduce'), (4,'atten'), (5,'cudaMemcpyAsync'),
          (6,'cudaStreamSynchronize'),(7,'sensitive/path/not-for-public');
        CREATE TABLE NVTX_EVENTS(start, end, globalTid, text, textId);
        INSERT INTO NVTX_EVENTS VALUES
          (0,500000,16777219,NULL,1),
          (500000,7000000,16777219,'u236/r0/c0/grad/run_trunk',NULL),
          (1000000,2000000,16777219,'u236/r0/c0/grad/_attention',NULL),
          (7000000,9000000,16777219,'u236/r0/c0/grad/_sync_and_average_grads',NULL),
          (10000000,11000000,16777219,'u237/r0/c-1/no_grad/ema',NULL),
          (13000000,14000000,16777219,'u238/r0/c-1/no_grad/ema',NULL);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(
            start,end,globalTid,correlationId,nameId);
        INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
          (1200000,1800000,16777219,20,2), (2200000,2800000,16777219,21,2),
          (2700000,3800000,16777220,22,2), (7500000,7800000,16777219,23,5),
          (7800000,8200000,16777219,24,6), (1200000,1800000,33554435,20,2);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
            start,end,globalPid,correlationId,deviceId,contextId,streamId,
            shortName,demangledName,gridX);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
          (2000000,5000000,16777216,20,0,4,3,4,4,32),
          (4000000,6000000,16777216,21,0,4,4,3,3,16),
          (9500000,11500000,16777216,22,0,4,4,4,4,2),
          (11500000,12000000,16777216,999,0,4,4,7,7,3),
          (2000000,5000000,33554432,20,2,4,3,4,4,32);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(
            start,end,globalPid,correlationId,deviceId,streamId,bytes,copyKind);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
          (7600000,7800000,16777216,23,0,5,4,2);
        CREATE TABLE OSRT_API(start,end,globalTid);
        INSERT INTO OSRT_API VALUES (3000000,3200000,16777219);
    """)
    return db


class ExtractTests(unittest.TestCase):
    def test_nested(self):
        ranges = Ranges(
            [(0, 15, "outer"), (0, 10, "nested"), (4, 6, "inner"), (15, 16, "next")]
        )
        self.assertEqual(
            [ranges.at(n) for n in [-1, 0, 4, 6, 10, 15, 16]],
            [None, "nested", "inner", "nested", "outer", "next", None],
        )
        with self.assertRaises(ValueError):
            Ranges([(0, 3, "one"), (1, 4, "two")])

    def test_union(self):
        self.assertEqual(union([(9, 10), (2, 3), (1, 9), (2, 2)]), [(1, 10)])
        self.assertEqual(duration([]), 0)
        self.assertEqual(intersection([(0, 10), (2, 8)], [(3, 4), (8, 9)]), 2)
        with self.assertRaises(ValueError):
            duration([(0, -1)])

    def test_attribution(self):
        with closing(fixture()) as db:
            report, private = extract(db, 0, 236, 237)
        self.assertFalse(report["warnings"])
        self.assertEqual(report["coverage"]["other_process_rows"], 1)
        self.assertEqual(report["coverage"]["outside_marker"], 1)
        self.assertEqual(report["coverage"]["unjoined_records"], 1)
        w = report["windows"]["236"]
        self.assertEqual(w["wall_ms"], 10)
        self.assertEqual(w["gpu_work_ms"], 5.7)
        self.assertEqual(w["gpu_busy_ms"], 4.7)
        self.assertEqual(w["nccl_without_other_activity_ms"], 1)
        self.assertEqual(w["host"]["api_sync_in_averaging"]["union_ms"], 0.4)
        self.assertEqual(w["host"]["osrt_ge_100us"]["without_recorded_gpu_ms"], 0)
        self.assertEqual(w["activity"]["DtoH"]["bytes_started"], 4)
        self.assertEqual(w["kernel_targets"][0]["solo_ms"], 2.5)
        self.assertEqual(report["issued_counts"]["236"]["small_DtoH_in_averaging"], 1)
        self.assertEqual(report["windows"]["237"]["gpu_busy_ms"], 2)
        self.assertEqual(private["launches"][0]["phase"], "_attention")
        self.assertEqual(private["launches"][0]["geometry"][0], 32)
        self.assertEqual(private["launches"][1]["phase"], "run_trunk")
        self.assertNotIn("sensitive", json.dumps(report))
        self.assertIn("sensitive", json.dumps(private))

    def test_note(self):
        with closing(fixture()) as db:
            report, _ = extract(db, 0, 236, 237)
        note, svg = render(report, "S01", "cueq", 384, "digest", 10)
        ElementTree.fromstring(svg)
        self.assertIn("Update 236 minus 237", note)
        self.assertIn("+30.0%", note)
        self.assertIn("../figures/S01.svg", note)
        report["windows"]["236"]["wall_ms"] += 1
        with self.assertRaises(ValueError):
            render(report, "S01", "cueq", 384, "digest")

    def test_partial(self):
        with closing(fixture()) as db:
            with self.assertRaises(ValueError):
                extract(db, 7, 236, 237)
            with self.assertRaises(ValueError):
                extract(db, 0, 238, 238)
            report, _ = extract(db, 0, 236, 238)
            self.assertTrue(report["warnings"])
            db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME")
            report, _ = extract(db, 0, 236, 237)
            self.assertTrue(report["warnings"])
            self.assertFalse(report["issued_phases"])
            db.execute("DROP TABLE CUPTI_ACTIVITY_KIND_KERNEL")
            db.execute("DROP TABLE CUPTI_ACTIVITY_KIND_MEMCPY")
            report, _ = extract(db, 0, 236, 237)
            self.assertTrue(report["warnings"])
            self.assertEqual(report["windows"]["236"]["gpu_busy_ms"], 0)

    def test_sweep_matches_brute_force(self):
        rng = random.Random(42)
        for _ in range(100):
            win = Window(0, 40 * NS_PER_MS)
            intervals = sorted(
                (rng.randint(-10, 38), rng.randint(1, 20)) for _ in range(10)
            )
            counts = [0] * 40
            for start, length in intervals:
                end = start + length
                for t in range(max(start, 0), min(40, end)):
                    counts[t] += 1
                win.record_gpu("kernel", start * NS_PER_MS, end * NS_PER_MS, 0, 0, "k")
            result = win.finish(0, {"k": {"short": "k"}})
            self.assertEqual(result["gpu_busy_ms"], 40 - counts.count(0))
            self.assertEqual(result["gpu_work_ms"], sum(counts))
            self.assertEqual(
                sum(k["solo_ms"] for k in result["kernel_targets"]), counts.count(1)
            )


if __name__ == "__main__":
    unittest.main()
