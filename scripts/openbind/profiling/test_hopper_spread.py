"""Exercise the H9 stdin reader on synthetic receipts with separate clocks."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import hopper_spread as hs
from scripts.openbind.profiling.test_hopper_placement import fixture, replaced
from scripts.openbind.profiling.test_observations import fixture as sensor


class WindowsTest(unittest.TestCase):
    def test_half_open_rank_clock(self):
        run = sensor()
        # Align a sample exactly with every update boundary on a shifted clock.
        for bound in run["bounds"]:
            bound[1] += 1_000_000
        for row in run["samples"]:
            row.update(t=row["t"] + 1_000_001, gpu=100, watts=199)
        run["samples"][20]["watts"] = 200
        run["samples"][21]["gpu"] = 99
        values = hs.rank_readings(run, 8)
        self.assertEqual(list(values), list(range(221, 401)))
        self.assertTrue(all(x["samples"] == 1 for x in values.values()))
        self.assertEqual(values[221]["full_gpu"], 1)
        self.assertEqual(values[221]["full_under_200w"], 0)
        self.assertEqual(values[222]["full_gpu"], 0)
        self.assertEqual(values[223]["full_under_200w"], 1)

    def test_distinct_tail_masks(self):
        def updates(tail):
            return {
                s: hs.update_stats(
                    [
                        dict(
                            seconds=10 if s in tail and rank == 3 else 3,
                            gpu=30 if s in tail and rank == 6 else 90,
                            cpu=17,
                            samples=2,
                            full_gpu=0,
                            full_under_200w=0,
                        )
                        for rank in range(16)
                    ]
                )
                for s in range(221, 401)
            }

        a, b = list(range(221, 230)), list(range(392, 401))
        result = hs.windows(updates(a), updates(b))
        self.assertEqual(result["reference_worst_steps"], a)
        self.assertEqual(result["candidate_worst_steps"], b)
        self.assertEqual(result["worst_overlap"], 0)
        for own, other in (("reference", "candidate"), ("candidate", "reference")):
            tail = result[f"{own}_worst9"]
            self.assertEqual(tail[own]["mean_max_rank_s"], 10)
            self.assertEqual(tail[own]["least_active_ranks"], [6] * 9)
            self.assertEqual(tail[own]["mean_gpu_spread_pp"], 60)
            self.assertEqual(tail[other]["mean_max_rank_s"], 3)
            self.assertEqual(tail[other]["least_active_ranks"], [-1] * 9)
            self.assertNotIn("fraction_under_200w_given_full", tail[own])
            self.assertEqual(result[f"{own}_other171"][own]["updates"], 171)


class ReaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.candidate = Path(tmp.name) / "candidate-root"
        cls.reference = Path(tmp.name) / "reference-root"
        cls.directory = fixture(cls.candidate, 4, "999991", 2)
        fixture(cls.reference, 2, "999992", 4, suite=True)
        cls.reader = subprocess.check_output(
            [sys.executable, "-B", hs.__file__, "--emit-reader"], text=True
        )

    def cli(self):
        return subprocess.run(
            [sys.executable, "-B", "-", "../reference-root"],
            input=self.reader,
            cwd=self.candidate,
            env={**os.environ, "PYTHONPATH": "candidate/src"},
            capture_output=True,
            text=True,
        )

    def test_reader(self):
        proc = self.cli()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("private", proc.stdout)
        self.assertNotIn("999991", proc.stdout)
        data = json.loads(proc.stdout)
        comp = data["comparison"]
        self.assertEqual(comp["lr_updates"], 200)
        self.assertEqual(comp["matched_samples"], 3200)
        self.assertEqual(comp["cross_node_ratio"], 2)
        self.assertEqual(data["candidate"]["per_node"], 4)
        self.assertEqual(data["overall"]["reference"]["samples"], 16 * 180 * 2)
        self.assertEqual(data["overall"]["candidate"]["samples"], 16 * 180)
        self.assertEqual(data["reference_worst9"]["candidate"]["full_gpu"], 16 * 9)
        self.assertEqual(data["worst_overlap"], 9)
        self.assertEqual(
            data["overall"]["reference"]["fraction_under_200w_given_full"], 1
        )

    def test_reject_bad_evidence(self):
        rank = self.directory / "metrics/rank-00015.jsonl"
        gauge = self.candidate / "observations/placement/gpu-00015.json"
        for path, before, after in (
            (rank, '"lr": 0.0003', '"lr": 0.0004'),
            (rank, hs.hp.sha(b"private-0-15"), hs.hp.sha(b"changed")),
            (gauge, "[221, 44]", "[221, 44.5]"),
            (gauge, "[400, 402]", "[399, 402]"),
        ):
            with self.subTest(before=before), replaced(path, before, after):
                proc = self.cli()
                self.assertNotEqual(proc.returncode, 0)
                self.assertFalse(proc.stdout)
                self.assertNotIn("private", proc.stderr)
                self.assertNotIn(str(self.candidate), proc.stderr)


if __name__ == "__main__":
    unittest.main()
